from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeVar, overload

import httpx
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError
from openai.types.chat.chat_completion import ChatCompletion
from openai.types.shared_params.response_format_json_schema import (
	JSONSchema,
	ResponseFormatJSONSchema,
)
from pydantic import BaseModel

from browser_use.llm.base import BaseChatModel
from browser_use.llm.exceptions import ModelProviderError, ModelRateLimitError
from browser_use.llm.messages import BaseMessage
from browser_use.llm.openrouter.serializer import OpenRouterMessageSerializer
from browser_use.llm.schema import SchemaOptimizer
from browser_use.llm.views import ChatInvokeCompletion, ChatInvokeUsage

T = TypeVar('T', bound=BaseModel)


def _repair_structured_output(content: str, output_format: type[T]) -> T | None:
	"""Best-effort repair of a structured-output payload that failed strict schema
	validation.

	Some models (notably gemini via OpenRouter's json_schema mode) intermittently
	emit an AgentOutput whose action items are the wrong shape: an action value
	given as a bare string (`{"done": "..."}`), a params object double-encoded as a
	JSON string, or the action list/item itself serialized as a string. These
	failures otherwise make browser-use burn retries and give up mid-task. We coerce
	the known-safe cases and re-validate; anything we cannot confidently repair
	returns None so the caller re-raises (no behavioural regression).
	"""
	import json

	try:
		obj = json.loads(content)
	except Exception:
		return None
	# whole payload double-encoded as a JSON string
	if isinstance(obj, str):
		try:
			obj = json.loads(obj)
		except Exception:
			return None
	if not isinstance(obj, dict):
		return None

	action = obj.get('action')
	if isinstance(action, str):  # action list serialized as a string
		try:
			action = json.loads(action)
		except Exception:
			action = None
	if isinstance(action, dict):  # single action object, not wrapped in a list
		action = [action]

	if isinstance(action, list):
		repaired_actions = []
		for item in action:
			if isinstance(item, str):  # action item serialized as a string
				try:
					item = json.loads(item)
				except Exception:
					continue
			if not isinstance(item, dict):
				continue
			fixed_item: dict = {}
			for key, value in item.items():
				if isinstance(value, str):
					# params object should be a dict; try to recover it
					try:
						decoded = json.loads(value)
					except Exception:
						decoded = None
					if isinstance(decoded, dict):
						fixed_item[key] = decoded
					elif key == 'done':
						# the finishing action reduced to a bare report string
						fixed_item[key] = {'text': value, 'success': True}
					else:
						fixed_item[key] = value  # leave; may fail -> re-raise
				elif value is None:
					fixed_item[key] = {}
				else:
					fixed_item[key] = value
			repaired_actions.append(fixed_item)
		obj['action'] = repaired_actions

	# required scaffolding fields the model sometimes omits alongside a bad action
	obj.setdefault('evaluation_previous_goal', '')
	obj.setdefault('memory', '')
	obj.setdefault('next_goal', '')
	obj.setdefault('thinking', None)

	try:
		return output_format.model_validate(obj)
	except Exception:
		return None


@dataclass
class ChatOpenRouter(BaseChatModel):
	"""
	A wrapper around OpenRouter's chat API, which provides access to various LLM models
	through a unified OpenAI-compatible interface.

	This class implements the BaseChatModel protocol for OpenRouter's API.
	"""

	# Model configuration
	model: str

	# Model params
	temperature: float | None = None
	top_p: float | None = None
	seed: int | None = None

	# Client initialization parameters
	api_key: str | None = None
	http_referer: str | None = None  # OpenRouter specific parameter for tracking
	base_url: str | httpx.URL = 'https://openrouter.ai/api/v1'
	timeout: float | httpx.Timeout | None = None
	max_retries: int = 10
	default_headers: Mapping[str, str] | None = None
	default_query: Mapping[str, object] | None = None
	http_client: httpx.AsyncClient | None = None
	_strict_response_validation: bool = False
	extra_body: dict[str, Any] | None = None

	# Static
	@property
	def provider(self) -> str:
		return 'openrouter'

	def _get_client_params(self) -> dict[str, Any]:
		"""Prepare client parameters dictionary."""
		# Define base client params
		base_params = {
			'api_key': self.api_key,
			'base_url': self.base_url,
			'timeout': self.timeout,
			'max_retries': self.max_retries,
			'default_headers': self.default_headers,
			'default_query': self.default_query,
			'_strict_response_validation': self._strict_response_validation,
			'top_p': self.top_p,
			'seed': self.seed,
		}

		# Create client_params dict with non-None values
		client_params = {k: v for k, v in base_params.items() if v is not None}

		# Add http_client if provided
		if self.http_client is not None:
			client_params['http_client'] = self.http_client

		return client_params

	def get_client(self) -> AsyncOpenAI:
		"""
		Returns an AsyncOpenAI client configured for OpenRouter.

		Returns:
		    AsyncOpenAI: An instance of the AsyncOpenAI client with OpenRouter base URL.
		"""
		if not hasattr(self, '_client'):
			client_params = self._get_client_params()
			self._client = AsyncOpenAI(**client_params)
		return self._client

	@property
	def name(self) -> str:
		return str(self.model)

	def _get_usage(self, response: ChatCompletion) -> ChatInvokeUsage | None:
		"""Extract usage information from the OpenRouter response."""
		if response.usage is None:
			return None

		prompt_details = getattr(response.usage, 'prompt_tokens_details', None)
		cached_tokens = prompt_details.cached_tokens if prompt_details else None

		return ChatInvokeUsage(
			prompt_tokens=response.usage.prompt_tokens,
			prompt_cached_tokens=cached_tokens,
			prompt_cache_creation_tokens=None,
			prompt_image_tokens=None,
			# Completion
			completion_tokens=response.usage.completion_tokens,
			total_tokens=response.usage.total_tokens,
		)

	@overload
	async def ainvoke(
		self, messages: list[BaseMessage], output_format: None = None, **kwargs: Any
	) -> ChatInvokeCompletion[str]: ...

	@overload
	async def ainvoke(self, messages: list[BaseMessage], output_format: type[T], **kwargs: Any) -> ChatInvokeCompletion[T]: ...

	async def ainvoke(
		self, messages: list[BaseMessage], output_format: type[T] | None = None, **kwargs: Any
	) -> ChatInvokeCompletion[T] | ChatInvokeCompletion[str]:
		"""
		Invoke the model with the given messages through OpenRouter.

		Args:
		    messages: List of chat messages
		    output_format: Optional Pydantic model class for structured output

		Returns:
		    Either a string response or an instance of output_format
		"""
		openrouter_messages = OpenRouterMessageSerializer.serialize_messages(messages)

		# Set up extra headers for OpenRouter
		extra_headers = {}
		if self.http_referer:
			extra_headers['HTTP-Referer'] = self.http_referer

		try:
			if output_format is None:
				# Return string response
				response = await self.get_client().chat.completions.create(
					model=self.model,
					messages=openrouter_messages,
					temperature=self.temperature,
					top_p=self.top_p,
					seed=self.seed,
					extra_headers=extra_headers,
					**(self.extra_body or {}),
				)

				usage = self._get_usage(response)
				return ChatInvokeCompletion(
					completion=response.choices[0].message.content or '',
					usage=usage,
				)

			else:
				# Create a JSON schema for structured output
				schema = SchemaOptimizer.create_optimized_json_schema(output_format)

				response_format_schema: JSONSchema = {
					'name': 'agent_output',
					'strict': True,
					'schema': schema,
				}

				# Return structured response
				response = await self.get_client().chat.completions.create(
					model=self.model,
					messages=openrouter_messages,
					temperature=self.temperature,
					top_p=self.top_p,
					seed=self.seed,
					response_format=ResponseFormatJSONSchema(
						json_schema=response_format_schema,
						type='json_schema',
					),
					extra_headers=extra_headers,
					**(self.extra_body or {}),
				)

				if response.choices[0].message.content is None:
					raise ModelProviderError(
						message='Failed to parse structured output from model response',
						status_code=500,
						model=self.name,
					)
				usage = self._get_usage(response)

				raw_content = response.choices[0].message.content
				try:
					parsed = output_format.model_validate_json(raw_content)
				except Exception:
					repaired = _repair_structured_output(raw_content, output_format)
					if repaired is None:
						# log the unrepairable payload for diagnosis, then re-raise
						try:
							import os as _os, time as _t
							_dir = _os.environ.get('BU_BADJSON_DIR')
							if _dir:
								_os.makedirs(_dir, exist_ok=True)
								with open(f'{_dir}/raw_{_t.time_ns()}.txt', 'w') as _f:
									_f.write(str(raw_content))
						except Exception:
							pass
						raise
					parsed = repaired

				return ChatInvokeCompletion(
					completion=parsed,
					usage=usage,
				)

		except RateLimitError as e:
			raise ModelRateLimitError(message=e.message, model=self.name) from e

		except APIConnectionError as e:
			raise ModelProviderError(message=str(e), model=self.name) from e

		except APIStatusError as e:
			raise ModelProviderError(message=e.message, status_code=e.status_code, model=self.name) from e

		except Exception as e:
			raise ModelProviderError(message=str(e), model=self.name) from e
