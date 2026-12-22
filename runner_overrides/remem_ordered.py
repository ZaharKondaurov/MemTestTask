"""FactConsolidation variant using source fact numbers as logical time."""

import json
import logging
import operator
import re
from bisect import bisect_right
from contextlib import contextmanager
from string import Template

from remem.information_extraction.episodic_gist_extraction_openai import EpisodicGistExtraction
from remem.utils.misc_utils import compute_mdhash_id


SOURCE_FACT = re.compile(r'^([0-9]+)\.\s+(.+)$', re.MULTILINE)
NUMBERED_GIST = re.compile(r'^Fact #([0-9]+):\s+.+$')
FACT_MARKER = re.compile(r'(?<!\S)([0-9]+)\.(?=\s|$)')
logger = logging.getLogger(__name__)

GIST_PROMPT = '''You are a structured information extractor for episodic memory.
Each input line starts with the original fact number followed by a period and its statement.
Extract exactly one concise gist for each numbered statement, preserving its meaning and number.
Treat the provided statements as authoritative, including contradictory or unusual statements.
Return valid JSON with one key "gists", whose value is a list of strings.
Each string must begin with "Fact #<original number>: " followed by the gist.
Copy the original number exactly, including zero. Do not infer calendar dates or change the facts.'''

FACT_PROMPT = '''Extract structured facts from passages to build episodic memory.
Each input line starts with the original fact number followed by a period and its statement.
Extract exactly one fact for each numbered statement, preserving its meaning and number.
Treat the provided statements as authoritative, including contradictory or unusual statements.
Use the previously extracted gists as additional context if provided.
Return valid JSON with one key "facts", whose value is a list of objects.
Each object must have non-empty string fields "subject", "predicate", and "object", plus "qualifiers".
The qualifiers value must be an object with exactly one key "fact_number", whose value is the
original number copied as a decimal string, including "0". It represents the order of observation.
Do not derive start dates, end dates, or timestamps from it. Keep entities free of number prefixes.'''


def remove_query_example(message):
    """Remove the example only from the input delivered to the memory agent."""
    prefix, marker, remainder = message.partition('\n\nFor example:')
    if marker:
        _, question_marker, question = remainder.partition('\n\n Now Answer the Question:')
        if question_marker:
            return prefix + question_marker + question
    return message


def records_by_chunk(context_chunks):
    """Recover numbered records inside memory extraction, retaining original chunk IDs.

    A record belongs to the chunk containing its last text character. This
    handles a number or statement split across the benchmark's chunk boundary.
    """
    starts = []
    offset = 0
    chunk_ids = []
    for chunk in context_chunks:
        starts.append(offset)
        offset += len(chunk) + 1
        chunk_ids.append(compute_mdhash_id(chunk, prefix='chunk-'))
    source = ' '.join(context_chunks)
    markers = []
    for match in FACT_MARKER.finditer(source):
        if int(match.group(1)) == len(markers):
            markers.append(match)
    if not markers:
        raise ValueError('No numbered facts in the benchmark context')

    records = {key: [] for key in chunk_ids}
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(source)
        statement = source[marker.end():end].rstrip()
        if not statement.strip():
            raise ValueError(f'Fact {index} has no text')
        last_character = marker.end() + len(statement) - 1
        chunk_index = bisect_right(starts, last_character) - 1
        records[chunk_ids[chunk_index]].append(f'{index}. {" ".join(statement.split())}')
    return {key: '\n'.join(lines) for key, lines in records.items()}


class OrderedEpisodicGistExtraction(EpisodicGistExtraction):
    def __init__(self, llm_model, global_config, context_chunks):
        super().__init__(llm_model, global_config)
        self.records = records_by_chunk(context_chunks)
        templates = self.prompt_template_manager.templates
        for name, prompt in [('episodic_gist_extraction', GIST_PROMPT), ('episodic_fact_extraction', FACT_PROMPT)]:
            templates[f'{name}_locomo'] = [
                {'role': 'system', 'content': Template(prompt)},
                {'role': 'user', 'content': Template('${prompt_user}')},
            ]

    def _extract_chunk(self, chunk_key, passage, json_mode=True, template='episodic_fact_extraction',
                       target='facts', gists=None):
        records = self.records[chunk_key]
        if not records:
            return {'chunk_id': chunk_key, 'response': '', 'metadata': {}, 'verbatim': passage, target: []}
        # Normalize numbered statements within the memory extractor only. The
        # original chunk is still used for indexing and the stored verbatim text.
        result = self._extract_records(chunk_key, records.splitlines(), json_mode, template, target, gists)
        result['verbatim'] = passage
        return result

    def _extract_records(self, chunk_key, records, json_mode, template, target, gists):
        result = super()._extract_chunk(chunk_key, '\n'.join(records), json_mode, template, target, gists)
        if result[target] is not None:
            return result

        metadata = result.get('metadata', {})
        error = metadata.get('error', metadata.get('Extraction Error', 'Unknown extraction error'))
        if not isinstance(error, ValueError) or len(records) == 1:
            raise RuntimeError(f'REMem could not extract {target} from facts {records[0].split(".", 1)[0]}–'
                               f'{records[-1].split(".", 1)[0]}: {error}')

        # A malformed response from a large request should not invalidate the
        # context. Retry smaller extraction batches, keeping source ordinals and
        # the original benchmark chunk intact. Valid API responses stay cached.
        midpoint = len(records) // 2
        logger.warning('Invalid ordered %s in %s; retrying %d records as %d + %d',
                       target, chunk_key, len(records), midpoint, len(records) - midpoint)
        parts = []
        for batch in (records[:midpoint], records[midpoint:]):
            batch_gists = None
            if gists:
                numbers = {int(record.split('.', 1)[0]) for record in batch}
                batch_gists = [gist for gist in gists if int(NUMBERED_GIST.fullmatch(gist).group(1)) in numbers]
            parts.append(self._extract_records(chunk_key, batch, json_mode, template, target, batch_gists))

        combined = [item for part in parts for item in part[target]]
        return {
            'chunk_id': chunk_key,
            'response': json.dumps({target: combined}, ensure_ascii=False),
            'metadata': {
                'prompt_tokens': sum(part['metadata'].get('prompt_tokens', 0) for part in parts),
                'completion_tokens': sum(part['metadata'].get('completion_tokens', 0) for part in parts),
                'cache_hit': all(part['metadata'].get('cache_hit', False) for part in parts),
            },
            'verbatim': '\n'.join(records),
            target: combined,
        }


def validate_ordered_extraction(messages, parsed):
    source = messages[-1]['content'].split('\n\nPreviously extracted gists for this session:')[0]
    expected = [int(number) for number, _ in SOURCE_FACT.findall(source)]
    if not expected:
        raise ValueError('No numbered source facts in extraction request')

    if messages[0]['content'].startswith('You are a structured information extractor'):
        numbers = []
        for gist in parsed['gists']:
            match = NUMBERED_GIST.fullmatch(gist) if isinstance(gist, str) else None
            if not match:
                raise ValueError('Each gist must contain its original fact number')
            numbers.append(int(match.group(1)))
    else:
        numbers = []
        for fact in parsed['facts']:
            if not isinstance(fact, dict):
                raise ValueError('Invalid ordered fact triple: expected an object')
            qualifiers = fact.get('qualifiers')
            if not isinstance(qualifiers, dict) or set(qualifiers) != {'fact_number'}:
                raise ValueError('Expected only the fact_number qualifier')
            number = qualifiers['fact_number']
            if not isinstance(number, str) or not number.isdecimal() or str(int(number)) != number:
                raise ValueError('fact_number must be an original decimal string')
            for key in ('subject', 'predicate', 'object'):
                if not isinstance(fact.get(key), str) or not fact[key].strip():
                    raise ValueError(f'Invalid ordered fact triple {number}: missing or invalid {key}')
            numbers.append(int(number))
    if sorted(numbers) != expected:
        raise ValueError(f'Extraction must cover every source fact exactly once (expected {len(expected)}, received {len(numbers)})')


def ordered_qa_messages(messages):
    """Use logical time in REMem's tool-selection and answer-generation prompts."""
    system = messages[0]['content']
    if 'Temporal Reasoning Example:' in system:
        before, _, after = system.partition('Temporal Reasoning Example:')
        _, _, output_format = after.partition('**Output Format:**')
        output_format = output_format.split('**Demo:**', 1)[0]
        system = (
            before + 'Fact order: use the original fact_number as logical time. '
            'Use start_fact_number and end_fact_number with numeric comparison operators, '
            "or ordering='desc' to retrieve newer matching facts first. "
            'Resolve conflicting facts using the larger number at every hop.\n\n'
            '**Output Format:**' + output_format
        )
    else:
        system += ('\nFor conflicting statements, select the largest fact_number at each hop. '
                   'Fact numbers order observations and are unrelated to calendar time.')
    return [dict(messages[0], content=system), *messages[1:]]


def fact_number(fact):
    return int(fact['qualifiers']['fact_number'])


class OrderedToolMixin:
    """Present native temporal filters as comparisons on source fact numbers."""

    def get_description(self):
        description = json.loads(super().get_description())
        properties = description['parameters']['properties']
        for name, replacement in [('start_time', 'start_fact_number'), ('end_time', 'end_fact_number')]:
            if name in properties:
                properties.pop(name)
                properties[replacement] = {
                    'type': 'string',
                    'description': f'Original fact number to compare using {name.split("_")[0]}_operator.'
                }
        for name, replacement in [('start_operator', 'start_fact_number'), ('end_operator', 'end_fact_number')]:
            if name in properties:
                properties[name]['description'] = f'Numeric comparison for {replacement}: lt, le, ge, gt, eq.'
        if 'ordering' in properties:
            properties['ordering']['description'] = 'Order by fact_number: asc (oldest first), desc (newest first).'
        return json.dumps(description)

    def execute(self, context, max_results=5, **kwargs):
        for name, legacy in [('start_fact_number', 'start_time'), ('end_fact_number', 'end_time')]:
            if name in kwargs:
                kwargs[legacy] = str(kwargs.pop(name))
        result = super().execute(context, max_results, **kwargs)
        result.observation = (result.observation.replace('start_time', 'start_fact_number')
                              .replace('end_time', 'end_fact_number')
                              .replace('temporal filter', 'fact order filter'))
        return result

    def _matches_temporal_filter(self, fact, start_time, end_time, start_operator='ge', end_operator='le'):
        comparisons = {'lt': operator.lt, 'le': operator.le, 'ge': operator.ge, 'gt': operator.gt, 'eq': operator.eq}
        number = fact_number(fact)
        return all(bound is None or bound == '' or comparisons[op](number, int(bound))
                   for bound, op in [(start_time, start_operator), (end_time, end_operator)])


@contextmanager
def ordered_graph_agent():
    """Use ordinal-aware tools in the native graph agent for one QA call."""
    from remem.agent import graph_agent
    from remem.agent.tools.base_tool import ToolType
    from remem.agent.tools.find_entity_contexts_tool import FindEntityContextsTool
    from remem.agent.tools.find_gist_contexts_tool import FindGistContextsTool
    from remem.agent.tools.lexical_retrieve_tool import LexicalRetrieveTool
    from remem.agent.tools.semantic_retrieve_tool import SemanticRetrieveTool

    class OrderedEntityTool(OrderedToolMixin, FindEntityContextsTool):
        def _get_temporal_sort_key(self, fact_dict, time_field):
            return fact_number(fact_dict)

    class OrderedGistTool(OrderedToolMixin, FindGistContextsTool):
        pass

    class OrderedLexicalTool(OrderedToolMixin, LexicalRetrieveTool):
        pass

    class OrderedSemanticTool(OrderedToolMixin, SemanticRetrieveTool):
        pass

    original = graph_agent.GraphAgent

    class OrderedGraphAgent(original):
        def _initialize_utils(self):
            # Preserve the qualifier even when the native agent falls back to
            # its node content map instead of the tool's returned content.
            for key, row in self.remem.episodic_embedding_stores['facts'].hash_id_to_row.items():
                self.node_chunks_dict[key] = row['content']
            super()._initialize_utils()
            self.tool_selector.tools.update({
                ToolType.FIND_ENTITY_CONTEXTS: OrderedEntityTool(self.remem),
                ToolType.FIND_GIST_CONTEXTS: OrderedGistTool(self.remem),
                ToolType.LEXICAL_RETRIEVE: OrderedLexicalTool(self.remem),
                ToolType.SEMANTIC_RETRIEVE: OrderedSemanticTool(self.remem),
            })

    graph_agent.GraphAgent = OrderedGraphAgent
    try:
        yield
    finally:
        graph_agent.GraphAgent = original
