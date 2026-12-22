"""MemoryAgentBench adapter for the upstream episodic-gist REMem agent."""

import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from threading import Lock

import numpy as np
import tiktoken
from filelock import FileLock
from remem.embedding_model.openai_embedding_client import CacheOpenAIEmbeddingModel
from remem.llm.openai_gpt import CacheOpenAI, cache_response
from remem.remem import ReMem
from remem.utils.config_utils import BaseConfig
from remem.utils.misc_utils import compute_mdhash_id


logger = logging.getLogger(__name__)
REMEM_REVISION = 'd87840be922c9815a3c97ec24d9c25e4af5c295a'


def write_json(path, data):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as file:
            temporary_path = file.name
            json.dump(data, file, indent=2)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


class BenchmarkLLM(CacheOpenAI):
    """Use REMem's request cache with validation before writing responses to it."""

    def __init__(self, max_tokens, response_validator=None, message_transform=None, defer_failures=False, **kwargs):
        super().__init__(**kwargs)
        self.llm_config.generate_params['max_tokens'] = max_tokens
        self.response_validator = response_validator
        self.message_transform = message_transform
        self.defer_failures = defer_failures
        self.stats_lock = Lock()
        self.reset_stats()

    def reset_stats(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.failed_requests = []

    @cache_response
    def _checked_infer(self, messages, **kwargs):
        for attempt in range(3):
            try:
                # The upstream cache decorator stores successful responses only.
                response, metadata = CacheOpenAI.infer.__wrapped__(self, messages, **kwargs)
                if not isinstance(response, str) or not response.strip():
                    raise ValueError('Empty LLM response')
                if (kwargs.get('response_format') or {}).get('type') == 'json_object':
                    parsed = json.loads(response)
                    if not isinstance(parsed, dict):
                        raise ValueError('Expected JSON object')
                    system_prompt = messages[0]['content']
                    if system_prompt.startswith('Extract structured facts') and not isinstance(parsed.get('facts'), list):
                        raise ValueError('Expected a facts list')
                    if system_prompt.startswith('You are a structured information extractor') and not isinstance(parsed.get('gists'), list):
                        raise ValueError('Expected a gists list')
                    if self.response_validator:
                        self.response_validator(messages, parsed)
                if metadata.get('finish_reason') == 'length':
                    raise ValueError('LLM response exceeded max_tokens')
                return response, metadata
            except Exception as error:
                if attempt == 2:
                    raise
                logger.warning('Invalid REMem LLM response, retrying (%s/2): %s', attempt + 1, error)

    def infer(self, messages, **kwargs):
        if self.message_transform:
            # The native agent logs this message list after inference.
            messages[:] = self.message_transform(messages)
        # OpenRouter providers accept conventional system messages.
        messages = [dict(message, role='system') if message['role'] == 'developer' else message
                    for message in messages]
        response, metadata, cache_hit = self._checked_infer(messages, **kwargs)
        with self.stats_lock:
            if not response or 'error' in metadata:
                if not self.defer_failures:
                    self.failed_requests.append(str(metadata.get('error', 'Empty response')))
            else:
                self.prompt_tokens += metadata.get('prompt_tokens') or 0
                self.completion_tokens += metadata.get('completion_tokens') or 0
        return response, metadata, cache_hit

    def check_requests(self):
        if self.failed_requests:
            raise RuntimeError(f'REMem LLM request failed: {self.failed_requests[0]}')


class BenchmarkEmbeddings(CacheOpenAIEmbeddingModel):
    """Prevent a provider failure from being cached as a zero embedding."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.failed_requests = []

    def _create_fallback_embedding(self, text, reason='content filtering'):
        raise RuntimeError(f'REMem embedding unavailable: {reason}')

    def batch_encode(self, texts, **kwargs):
        try:
            embeddings = super().batch_encode(texts, **kwargs)
            if not np.all(np.isfinite(embeddings)) or np.any(np.linalg.norm(embeddings, axis=1) == 0):
                raise ValueError('Invalid REMem embedding returned')
            return embeddings
        except Exception as error:
            self.failed_requests.append(str(error))
            raise

    def check_requests(self):
        if self.failed_requests:
            raise RuntimeError(f'REMem embedding request failed: {self.failed_requests[0]}')


class RememAgent:
    def __init__(self, agent_config, dataset_config, save_folder, context_chunks,
                 require_complete_memory=False):
        self.folder = Path(save_folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.folder / 'experiment.lock'))
        self.lock.acquire(timeout=0)
        try:
            self._initialize(agent_config, dataset_config, context_chunks, require_complete_memory)
        except BaseException:
            self.close()
            raise

    def _initialize(self, agent_config, dataset_config, context_chunks, require_complete_memory):
        api_key = os.getenv('OPENROUTER_API_KEY')
        if not api_key:
            raise RuntimeError('Set OPENROUTER_API_KEY in the project .env file')
        base_url = os.getenv('OPENROUTER_API_BASE') or 'https://openrouter.ai/api/v1'
        if agent_config['extract_method'] != 'episodic_gist':
            raise ValueError('The benchmark adapter requires episodic_gist extraction')
        if agent_config['remem_revision'] != REMEM_REVISION:
            raise ValueError('Unexpected REMem revision in the agent configuration')
        self.ordered_facts = agent_config.get('ordered_facts', False)
        self.remove_query_example = self.ordered_facts or agent_config.get('remove_query_example', False)

        fingerprint_data = {
            'revision': REMEM_REVISION,
            'agent': {key: value for key, value in agent_config.items() if key != 'output_dir'},
            'dataset': {key: value for key, value in dataset_config.items() if key != 'max_test_queries'},
            'context_chunks': context_chunks,
            'base_url': base_url,
        }
        fingerprint = hashlib.sha256(json.dumps(fingerprint_data, sort_keys=True).encode()).hexdigest()
        manifest_path = self.folder / 'checkpoint.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest['fingerprint'] != fingerprint:
                raise RuntimeError('REMem configuration or context changed. Use a new output directory.')
        else:
            manifest = {'fingerprint': fingerprint, 'completed': False, 'chunks': len(context_chunks)}
            if require_complete_memory:
                raise RuntimeError('Partial answers exist without a REMem memory checkpoint.')
            write_json(manifest_path, manifest)

        completed = manifest['completed']
        if require_complete_memory and not completed:
            raise RuntimeError('Partial answers exist, but the REMem memory checkpoint is incomplete.')

        index_dir = self.folder / 'index'
        if completed:
            for name in manifest['index_files']:
                if not (index_dir / name).is_file():
                    raise RuntimeError(f'REMem memory checkpoint is missing {name}')
        elif index_dir.exists():
            # A partial index cannot be opened reliably by REMem. Its API caches
            # are outside the index directory and survive this rebuild.
            shutil.rmtree(index_dir)
        index_dir.mkdir(exist_ok=True)

        config = BaseConfig(
            dataset='fact_consolidation',
            llm_name=agent_config['model'],
            llm_base_url=base_url,
            embedding_model_name=agent_config['embedding_model'],
            extract_method=agent_config['extract_method'],
            temperature=agent_config['temperature'],
            seed=dataset_config['seed'],
            preprocess_chunk_func='none',
            preprocess_chunk_max_token_size=None,
            preprocess_chunk_overlap_token_size=0,
            qa_top_k=agent_config['retrieve_num'],
            retrieval_top_k=agent_config['retrieval_top_k'],
            linking_top_k=agent_config['linking_top_k'],
            agent_max_steps=agent_config['agent_max_steps'],
            do_eval_retrieval=False,
            do_eval_qa=False,
        )
        config.save_dir = str(index_dir)
        llm_options = dict(
            llm_name=config.llm_name, llm_base_url=base_url, api_key=api_key,
            temperature=config.temperature, seed=config.seed,
            cache_dir=str(self.folder / 'llm_cache'),
        )
        extraction_options, qa_options = {}, {}
        if self.ordered_facts:
            from remem_ordered import ordered_qa_messages, validate_ordered_extraction

            extraction_options['response_validator'] = validate_ordered_extraction
            # The ordered extractor recovers failed validation by splitting its
            # extraction requests; it raises itself if recovery exhausts a record.
            extraction_options['defer_failures'] = True
            qa_options['message_transform'] = ordered_qa_messages
        extract_llm = BenchmarkLLM(cache_filename='extraction.sqlite',
                                   max_tokens=agent_config['memory_llm_max_tokens'], **llm_options, **extraction_options)
        self.qa_llm = BenchmarkLLM(cache_filename='qa.sqlite',
                                    max_tokens=agent_config['reasoning_llm_max_tokens'], **llm_options, **qa_options)
        self.remem = ReMem(global_config=config, working_dir=str(index_dir),
                           llm=extract_llm, extract_llm=extract_llm, qa_llm=self.qa_llm)
        self.embeddings = BenchmarkEmbeddings(
            cache_filename=str(self.folder / 'embeddings.sqlite'),
            global_config=config, embedding_model_name=config.embedding_model_name,
            api_key=api_key, base_url=base_url,
        )
        self.remem.set_embedding_model(self.embeddings)

        # FactConsolidation is document-style input. Use REMem's existing
        # document extraction templates, instead of its conversation fallback.
        templates = self.remem.openie.prompt_template_manager.templates
        for name in ('episodic_gist_extraction', 'episodic_fact_extraction'):
            templates[f'{name}_locomo'] = templates[f'{name}_wikipedia']
        if self.ordered_facts:
            from remem_ordered import OrderedEpisodicGistExtraction

            self.remem.openie = OrderedEpisodicGistExtraction(extract_llm, config, context_chunks)

        start = time.monotonic()
        self.remem.index(context_chunks)
        extract_llm.check_requests()
        self.embeddings.check_requests()
        self._validate_index(context_chunks)
        if completed:
            self.memory_construction_time = manifest['memory_construction_time']
            logger.info('Loaded completed REMem graph from %s', index_dir)
        else:
            self.memory_construction_time = time.monotonic() - start
            index_files = [str(path.relative_to(index_dir)) for path in index_dir.rglob('*')
                           if path.is_file()]
            manifest.update(completed=True, memory_construction_time=self.memory_construction_time,
                            index_files=index_files)
            write_json(manifest_path, manifest)
        self.tokenizer = tiktoken.encoding_for_model('gpt-4o-mini')

    def _validate_index(self, context_chunks):
        with open(self.remem.openie_results_path) as file:
            extracted = json.load(file)['docs']
        expected = {compute_mdhash_id(chunk, prefix='chunk-') for chunk in context_chunks}
        if {item['chunk_id'] for item in extracted} != expected:
            raise RuntimeError('The REMem extraction cache does not cover every context chunk.')
        if any(not isinstance(item.get(key), list) for item in extracted for key in ('facts', 'gists')):
            raise RuntimeError('REMem returned incomplete fact/gist extraction.')
        if not self.remem.graph.vcount():
            raise RuntimeError('REMem finished indexing without graph nodes.')
        if self.ordered_facts:
            from remem_ordered import FACT_PROMPT, GIST_PROMPT, NUMBERED_GIST, validate_ordered_extraction

            by_id = {item['chunk_id']: item for item in extracted}
            fact_store = self.remem.episodic_embedding_stores['facts']
            for chunk in context_chunks:
                chunk_id = compute_mdhash_id(chunk, prefix='chunk-')
                item = by_id[chunk_id]
                if item['verbatim'] != chunk:
                    raise RuntimeError('REMem changed the original benchmark chunk in verbatim memory')
                records = self.remem.openie.records[chunk_id]
                if not records:
                    if item['facts'] or item['gists']:
                        raise RuntimeError('REMem extracted facts from a chunk without complete records')
                    continue
                for prompt, key in [(FACT_PROMPT, 'facts'), (GIST_PROMPT, 'gists')]:
                    validate_ordered_extraction([{'content': prompt}, {'content': records}], {key: item[key]})
            stored_numbers = {int(row['metadata']['qualifiers']['fact_number'])
                              for row in fact_store.hash_id_to_row.values()}
            expected_numbers = {int(fact['qualifiers']['fact_number']) for item in extracted for fact in item['facts']}
            if stored_numbers != expected_numbers:
                raise RuntimeError('REMem fact store lost source fact numbers')
            gist_store = self.remem.episodic_embedding_stores['gists']
            stored_gist_numbers = {int(NUMBERED_GIST.fullmatch(row['content']).group(1))
                                   for row in gist_store.hash_id_to_row.values()}
            if stored_gist_numbers != expected_numbers:
                raise RuntimeError('REMem gist store lost source fact numbers')

    def send_message(self, message, memorizing=False, query_id=None, context_id=None):
        if memorizing:
            raise ValueError('REMem indexes the complete context in one call')
        start = time.monotonic()
        self.qa_llm.reset_stats()
        self.embeddings.failed_requests.clear()
        if self.remove_query_example:
            from remem_ordered import remove_query_example
            message = remove_query_example(message)
        if self.ordered_facts:
            from remem_ordered import ordered_graph_agent

            with ordered_graph_agent():
                solutions, *_ = self.remem.rag_for_qa([message], parallel=False, to_save=False)
        else:
            solutions, *_ = self.remem.rag_for_qa([message], parallel=False, to_save=False)
        self.qa_llm.check_requests()
        self.embeddings.check_requests()
        solution = solutions[0]
        if not isinstance(solution.answer, str) or not solution.answer.strip():
            raise RuntimeError('REMem did not produce an answer')

        # Normalize NumPy values in agent traces for the benchmark JSON writer.
        trace = json.loads(json.dumps(solution.agent_session_logs, default=_json_numpy))
        return {
            'output': solution.answer,
            **({'agent_query': message} if self.remove_query_example else {}),
            'input_len': self.qa_llm.prompt_tokens,
            'output_len': self.qa_llm.completion_tokens,
            'answer_len': len(self.tokenizer.encode(solution.answer, disallowed_special=())),
            'memory_construction_time': self.memory_construction_time,
            'query_time_len': time.monotonic() - start,
            'retrieved_docs': solution.docs,
            'reasoning_trace': solution.qa_rationale,
            'agent_session_logs': trace,
        }

    def close(self):
        self.lock.release()


def _json_numpy(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot serialize {type(value).__name__}')
