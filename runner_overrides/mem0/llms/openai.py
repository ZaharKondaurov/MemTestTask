import json
import logging
import os
import time
import warnings
from typing import Dict, List, Optional

from openai import OpenAI

from mem0.configs.llms.base import BaseLlmConfig
from mem0.llms.base import LLMBase
from mem0.memory.utils import remove_code_blocks

logger = logging.getLogger(__name__)


def create_chat_completion(client, params, parse_response=None):
    for attempt in range(3):
        response = client.chat.completions.create(**params)
        try:
            choices = getattr(response, "choices", None)
            choice = choices[0] if choices else None
            error = getattr(response, "error", None) or getattr(choice, "error", None)
            generation_id = getattr(response, "id", None)
            if error:
                code = error.get("code") if isinstance(error, dict) else getattr(error, "code", None)
                message = error.get("message") if isinstance(error, dict) else getattr(error, "message", None)
                details = f"Provider error {code}: {message} (generation_id={generation_id})"
                if str(code) in {"400", "401", "402", "403", "404", "413", "422"}:
                    raise RuntimeError(details)
                raise ValueError(details)
            if choice is None or getattr(choice, "message", None) is None:
                raise ValueError(f"Provider returned no completion (generation_id={generation_id})")
            if choice.finish_reason == "error":
                raise ValueError(f"Provider reported a generation error (generation_id={generation_id})")
            if choice.finish_reason == "content_filter":
                raise RuntimeError(f"Provider filtered the response (generation_id={generation_id})")
            if parse_response is not None:
                return parse_response(response)
            if not isinstance(choice.message.content, str) or not choice.message.content.strip():
                raise ValueError(f"Provider returned no answer text (generation_id={generation_id})")
            if getattr(response, "usage", None) is None:
                raise ValueError(f"Provider returned no token usage (generation_id={generation_id})")
            return response
        except ValueError as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Mem0 received an incomplete or invalid response after 3 attempts "
                    f"(model={params.get('model')}, max_tokens={params.get('max_tokens')}): {exc}"
                ) from exc
            logger.warning("Invalid response from Mem0 LLM; retrying (%d/2): %s", attempt + 1, exc)
            time.sleep(2**attempt)


class OpenAILLM(LLMBase):
    def __init__(self, config: Optional[BaseLlmConfig] = None):
        super().__init__(config)

        if not self.config.model:
            self.config.model = "gpt-4o-mini"

        if os.environ.get("OPENROUTER_API_KEY"):  # Use OpenRouter
            if "/" not in self.config.model:
                self.config.model = f"openai/{self.config.model}"
            self.client = OpenAI(
                api_key=os.environ.get("OPENROUTER_API_KEY"),
                base_url=self.config.openrouter_base_url
                or os.getenv("OPENROUTER_API_BASE")
                or "https://openrouter.ai/api/v1",
            )
        else:
            api_key = self.config.api_key or os.getenv("OPENAI_API_KEY")
            base_url = (
                self.config.openai_base_url
                or os.getenv("OPENAI_API_BASE")
                or os.getenv("OPENAI_BASE_URL")
                or "https://api.openai.com/v1"
            )
            if os.environ.get("OPENAI_API_BASE"):
                warnings.warn(
                    "The environment variable 'OPENAI_API_BASE' is deprecated and will be removed in the 0.1.80. "
                    "Please use 'OPENAI_BASE_URL' instead.",
                    DeprecationWarning,
                )

            self.client = OpenAI(api_key=api_key, base_url=base_url)

    def _parse_response(self, response, tools):
        """
        Process the response based on whether tools are used or not.

        Args:
            response: The raw response from API.
            tools: The list of tools provided in the request.

        Returns:
            str or dict: The processed response.
        """
        if tools:
            processed_response = {
                "content": response.choices[0].message.content,
                "tool_calls": [],
            }

            if response.choices[0].message.tool_calls:
                for tool_call in response.choices[0].message.tool_calls:
                    if not isinstance(tool_call.function.arguments, str):
                        raise ValueError("Tool arguments must be JSON text")
                    arguments = json.loads(tool_call.function.arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object")
                    processed_response["tool_calls"].append(
                        {
                            "name": tool_call.function.name,
                            "arguments": arguments,
                        }
                    )

            return processed_response
        else:
            return response.choices[0].message.content

    def generate_response(
        self,
        messages: List[Dict[str, str]],
        response_format=None,
        tools: Optional[List[Dict]] = None,
        tool_choice: str = "auto",
    ):
        """
        Generate a response based on the given messages using OpenAI.

        Args:
            messages (list): List of message dicts containing 'role' and 'content'.
            response_format (str or object, optional): Format of the response. Defaults to "text".
            tools (list, optional): List of tools that the model can call. Defaults to None.
            tool_choice (str, optional): Tool choice method. Defaults to "auto".

        Returns:
            str: The generated response.
        """
        params = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "top_p": self.config.top_p,
        }

        if os.getenv("OPENROUTER_API_KEY"):
            openrouter_params = {}
            if tools or response_format:
                openrouter_params["extra_body"] = {"provider": {"require_parameters": True}}
            if self.config.models:
                openrouter_params["models"] = self.config.models
                openrouter_params["route"] = self.config.route
                params.pop("model")

            if self.config.site_url and self.config.app_name:
                extra_headers = {
                    "HTTP-Referer": self.config.site_url,
                    "X-Title": self.config.app_name,
                }
                openrouter_params["extra_headers"] = extra_headers

            params.update(**openrouter_params)

        if response_format:
            params["response_format"] = response_format
        if tools:  # TODO: Remove tools if no issues found with new memory addition logic
            params["tools"] = tools
            params["tool_choice"] = tool_choice

        response_type = response_format.get("type") if isinstance(response_format, dict) else None
        expects_json = response_type in ("json_object", "json_schema")

        def parse_response(response):
            if (tools or expects_json) and response.choices[0].finish_reason == "length":
                raise ValueError("The structured response reached the output token limit")
            parsed_response = self._parse_response(response, tools)
            if expects_json and not tools:
                if not isinstance(parsed_response, str):
                    raise ValueError("The structured response contains no JSON text")
                json_response = json.loads(remove_code_blocks(parsed_response))
                if response_type == "json_object" and not isinstance(json_response, dict):
                    raise ValueError("The structured response must contain a JSON object")
            return parsed_response

        return create_chat_completion(self.client, params, parse_response)
