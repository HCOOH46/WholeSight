from __future__ import annotations

import asyncio
import atexit
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, ClassVar, Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from .contracts import ToolServerError, error_observation
from .keep_text import build_keep_text_encoder
from .mas_protocol import region_fork_tool_schema
from .model_observation import model_tool_response_text
from .server import WsiToolServer
from .tool_catalog import model_tool_schemas, validate_tool_arguments
from .visual_context import JpegModelImageStore

_STATE_KEY = "wsi_tool_state_v1"


class VerlWsiRuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["native"] = "native"
    feature_root: str
    artifact_root: str
    model_image_root: str | None = None
    registry_path: str | None = None
    keep_model_name: str = "Astaxanthin/KEEP"
    device: str = "cuda:0"
    keep_batch_size: int = 8
    expected_feature_dim: int = 768
    call_lease_seconds: float = 600.0
    call_wait_timeout: float = 600.0
    slide_pool_size: int = 4
    keep_index_cache_entries: int = 16
    keep_feature_cache_entries: int = 8
    keep_feature_cache_max_bytes: int = 4 * 1024**3
    keep_scoring_max_batch_queries: int = 32
    keep_scoring_max_wait_ms: float = 8.0
    tool_executor_workers: int = 128
    openslide_workers: int = 128
    image_encode_workers: int = 64
    artifact_write_workers: int = 64
    navigation_render_parallelism: int = 4
    render_cache_entries: int = 128
    render_cache_max_bytes: int = 1024 * 1024**2
    keep_scoring_workers: int = 4
    tool_invocation_attempts: int = 3
    tool_invocation_backoff_seconds: float = 0.25
    require_local_runtime: bool = True


class VerlWsiSessionBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    session_id: str
    slide_id: str
    slide_path: str
    feature_path: str
    artifacts_path: str


_runtime_lock = threading.RLock()
_runtime_servers: dict[str, WsiToolServer] = {}
_tool_executors: dict[int, ThreadPoolExecutor] = {}
_SESSION_REGISTRATION_ATTEMPTS = 3
_SESSION_REGISTRATION_BACKOFF_SECONDS = 0.25


def _get_tool_executor(workers: int) -> ThreadPoolExecutor:
    if workers <= 0:
        raise ValueError("tool_executor_workers must be positive")
    with _runtime_lock:
        executor = _tool_executors.get(workers)
        if executor is None:
            executor = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="wsi-tool"
            )
            _tool_executors[workers] = executor
        return executor


def _runtime_key(config: VerlWsiRuntimeConfig) -> str:
    return json.dumps(
        config.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _get_server(config: VerlWsiRuntimeConfig) -> WsiToolServer:
    key = _runtime_key(config)
    with _runtime_lock:
        server = _runtime_servers.get(key)
        if server is not None:
            return server
        encoder = build_keep_text_encoder(
            model_name=config.keep_model_name,
            device=config.device,
            batch_size=config.keep_batch_size,
        )
        server = WsiToolServer(
            feature_root=config.feature_root,
            artifact_root=config.artifact_root,
            text_encoder=encoder,
            registry_path=config.registry_path,
            call_lease_seconds=config.call_lease_seconds,
            call_wait_timeout=config.call_wait_timeout,
            slide_pool_size=config.slide_pool_size,
            keep_index_cache_entries=config.keep_index_cache_entries,
            keep_feature_cache_entries=config.keep_feature_cache_entries,
            keep_feature_cache_max_bytes=config.keep_feature_cache_max_bytes,
            keep_scoring_max_batch_queries=config.keep_scoring_max_batch_queries,
            keep_scoring_max_wait_ms=config.keep_scoring_max_wait_ms,
            keep_scoring_workers=config.keep_scoring_workers,
            openslide_workers=config.openslide_workers,
            image_encode_workers=config.image_encode_workers,
            artifact_write_workers=config.artifact_write_workers,
            navigation_render_parallelism=config.navigation_render_parallelism,
            render_cache_entries=config.render_cache_entries,
            render_cache_max_bytes=config.render_cache_max_bytes,
            expected_feature_dim=config.expected_feature_dim,
            require_local_runtime=config.require_local_runtime,
        )
        _runtime_servers[key] = server
        return server


def _close_runtime_servers() -> None:
    with _runtime_lock:
        servers = list(_runtime_servers.values())
        executors = list(_tool_executors.values())
        _runtime_servers.clear()
        _tool_executors.clear()
    for server in servers:
        try:
            server.close()
        except Exception:
            pass
    for executor in executors:
        executor.shutdown(wait=True, cancel_futures=False)


atexit.register(_close_runtime_servers)


async def _to_thread_quiescent(
    executor: ThreadPoolExecutor, function: Any, *args: Any
) -> Any:
    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(loop.run_in_executor(executor, function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
        if task.done():
            try:
                task.result()
            except BaseException:
                pass
        raise


def _canonical_tool_schema(tool_name: str) -> OpenAIFunctionToolSchema:
    for schema in model_tool_schemas():
        if schema["function"]["name"] == tool_name:
            return OpenAIFunctionToolSchema.model_validate(schema)
    raise ValueError(f"canonical tool schema is missing: {tool_name}")


def _schema_json(schema: OpenAIFunctionToolSchema) -> str:
    return json.dumps(
        schema.model_dump(exclude_none=True),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _agent_state(agent_data: Any) -> dict[str, Any]:
    if agent_data is None or not isinstance(
        getattr(agent_data, "extra_fields", None), dict
    ):
        raise RuntimeError("verl ToolAgentLoop did not provide AgentData.extra_fields")
    state = agent_data.extra_fields.setdefault(_STATE_KEY, {})
    if not isinstance(state, dict):
        raise RuntimeError(f"AgentData.extra_fields[{_STATE_KEY!r}] must be a dict")
    return state


def _safe_call_id(tool_name: str, agent_data: Any) -> str:
    request_id = str(getattr(agent_data, "request_id", "") or uuid.uuid4().hex)
    pending = getattr(agent_data, "_pending_tool_call_ids", None)
    if isinstance(pending, list) and pending and isinstance(pending[0], str):
        return pending[0]

    assistant_turn = int(getattr(agent_data, "assistant_turns", 0) or 0)
    return f"verl_{request_id}_{assistant_turn:02d}_{tool_name}"


def _runtime_session_id(
    binding: VerlWsiSessionBinding, agent_data: Any
) -> str:
    """Derive one backend session per rollout while preserving source lineage."""

    request_id = str(getattr(agent_data, "request_id", "") or "")
    if not request_id:
        raise RuntimeError("AgentData.request_id is required for WSI session isolation")
    payload = {
        "binding": binding.model_dump(mode="json"),
        "request_id": request_id,
    }
    digest = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    runtime_session_id = f"verl_rollout_{digest[:40]}"
    runtime_binding = {
        "runtime_session_id": runtime_session_id,
        "lineage_session_id": binding.session_id,
        "request_id": request_id,
    }
    extra_fields = getattr(agent_data, "extra_fields", None)
    if not isinstance(extra_fields, dict):
        raise RuntimeError("verl ToolAgentLoop did not provide AgentData.extra_fields")
    existing = extra_fields.setdefault("wsi_runtime_binding_v1", runtime_binding)
    if existing != runtime_binding:
        raise RuntimeError("WSI source binding changed within one rollout")
    return runtime_session_id


class _WsiBaseTool(BaseTool):
    tool_name: ClassVar[str]

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None):
        runtime_config = VerlWsiRuntimeConfig.model_validate(config)
        canonical_schema = _canonical_tool_schema(self.tool_name)
        if tool_schema is not None and _schema_json(tool_schema) != _schema_json(
            canonical_schema
        ):
            raise ValueError(
                f"configured schema for {self.tool_name} differs from canonical tool_catalog.py"
            )
        super().__init__(
            config=runtime_config.model_dump(), tool_schema=canonical_schema
        )
        self.runtime_config = runtime_config
        if runtime_config.tool_invocation_attempts <= 0:
            raise ValueError("tool_invocation_attempts must be positive")
        if runtime_config.tool_invocation_backoff_seconds < 0:
            raise ValueError("tool_invocation_backoff_seconds must be nonnegative")
        self._tool_executor = _get_tool_executor(runtime_config.tool_executor_workers)
        self.model_image_store = (
            JpegModelImageStore(runtime_config.model_image_root)
            if runtime_config.model_image_root
            else None
        )
        self._server: WsiToolServer | None = None
        self._server_lock = threading.RLock()
        self._instances: dict[str, VerlWsiSessionBinding] = {}
        self._instances_lock = threading.RLock()

    @property
    def server(self) -> WsiToolServer:
        """Load KEEP/backend only when a rollout executes the tool."""
        with self._server_lock:
            if self._server is None:
                self._server = _get_server(self.runtime_config)
            return self._server

    async def create(
        self, instance_id: str | None = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        create_kwargs = kwargs.get("create_kwargs", {})
        binding = VerlWsiSessionBinding.model_validate(create_kwargs)
        resolved = instance_id or f"verl_instance_{uuid.uuid4().hex}"
        with self._instances_lock:
            existing = self._instances.get(resolved)
            if existing is not None and existing != binding:
                raise ValueError(
                    f"tool instance already exists with different sources: {resolved}"
                )
            self._instances[resolved] = binding
        return resolved, ToolResponse()

    def _binding(self, instance_id: str) -> VerlWsiSessionBinding:
        with self._instances_lock:
            binding = self._instances.get(instance_id)
        if binding is None:
            raise KeyError(f"unknown or released tool instance: {instance_id}")
        return binding

    def _infra_failure_observation(
        self,
        *,
        binding: VerlWsiSessionBinding,
        runtime_session_id: str,
        call_id: str,
        phase: str,
        error_code: str,
        exc: Exception,
    ) -> dict[str, Any]:
        message = f"{type(exc).__name__}: {exc}"
        print(
            f"[WSI_TOOL_INFRA_ERROR] phase={phase} code={error_code} "
            f"tool={self.tool_name} slide_id={binding.slide_id} "
            f"runtime_session_id={runtime_session_id} error={message}",
            flush=True,
        )
        return error_observation(
            self.tool_name,
            call_id,
            ToolServerError(
                error_code,
                f"{phase}: {message}",
                retryable=True,
            ),
        )

    def _register_session_with_retry(
        self,
        *,
        binding: VerlWsiSessionBinding,
        runtime_session_id: str,
    ) -> dict[str, Any]:
        for attempt in range(1, _SESSION_REGISTRATION_ATTEMPTS + 1):
            try:
                return self.server.register_session(
                    session_id=runtime_session_id,
                    slide_id=binding.slide_id,
                    slide_path=binding.slide_path,
                    feature_path=binding.feature_path,
                    artifacts_path=binding.artifacts_path,
                )
            except OSError as exc:
                if attempt >= _SESSION_REGISTRATION_ATTEMPTS:
                    raise
                delay = _SESSION_REGISTRATION_BACKOFF_SECONDS * attempt
                print(
                    "[WSI_SESSION_REGISTRATION_RETRY] "
                    f"tool={self.tool_name} slide_id={binding.slide_id} "
                    f"runtime_session_id={runtime_session_id} "
                    f"attempt={attempt}/{_SESSION_REGISTRATION_ATTEMPTS} "
                    f"delay_seconds={delay:.2f} "
                    f"error={type(exc).__name__}: {exc}",
                    flush=True,
                )
                time.sleep(delay)
        raise AssertionError("unreachable session registration retry state")

    def _execute_sync(
        self,
        binding: VerlWsiSessionBinding,
        runtime_session_id: str,
        parameters: dict[str, Any],
        call_id: str,
        queue_submitted_at: float,
    ) -> tuple[dict[str, Any], list[Image.Image], dict[str, Any] | None]:
        execution_started_at = time.monotonic()
        session_info: dict[str, Any] | None = None
        try:
            session_info = self._register_session_with_retry(
                binding=binding,
                runtime_session_id=runtime_session_id,
            )
        except Exception as exc:
            observation = self._infra_failure_observation(
                binding=binding,
                runtime_session_id=runtime_session_id,
                call_id=call_id,
                phase="session_registration",
                error_code="session_registration_failed",
                exc=exc,
            )
            return observation, [], None

        observation: dict[str, Any]
        for attempt in range(1, self.runtime_config.tool_invocation_attempts + 1):
            try:
                observation = self.server.invoke_model_tool(
                    session_id=runtime_session_id,
                    tool_name=self.tool_name,
                    arguments=parameters,
                    call_id=call_id,
                )
            except Exception as exc:
                observation = self._infra_failure_observation(
                    binding=binding,
                    runtime_session_id=runtime_session_id,
                    call_id=call_id,
                    phase="tool_invocation",
                    error_code="tool_invocation_failed",
                    exc=exc,
                )
                return observation, [], session_info

            error = observation.get("error") or {}
            if observation.get("ok") or not bool(error.get("retryable")):
                break
            if attempt >= self.runtime_config.tool_invocation_attempts:
                break
            delay = self.runtime_config.tool_invocation_backoff_seconds * attempt
            print(
                "[WSI_TOOL_INVOCATION_RETRY] "
                f"tool={self.tool_name} slide_id={binding.slide_id} "
                f"slide_path={binding.slide_path} "
                f"runtime_session_id={runtime_session_id} call_id={call_id} "
                f"attempt={attempt}/{self.runtime_config.tool_invocation_attempts} "
                f"delay_seconds={delay:.2f} "
                f"error_code={error.get('code') or 'unknown'} "
                f"error_message={error.get('message') or ''}",
                flush=True,
            )
            time.sleep(delay)

        images: list[Image.Image] = []
        if observation.get("ok"):
            try:
                for artifact in observation.get("images", []):
                    path = self.server.resolve_session_artifact(
                        runtime_session_id,
                        artifact["artifact_uri"],
                        expected_sha256=artifact["sha256"],
                    )
                    model_path = (
                        self.model_image_store.prepare(
                            path, expected_sha256=artifact["sha256"]
                        ).path
                        if self.model_image_store is not None
                        else Path(path)
                    )
                    with Image.open(model_path) as source:
                        images.append(source.convert("RGB").copy())
            except Exception as exc:
                observation = self._infra_failure_observation(
                    binding=binding,
                    runtime_session_id=runtime_session_id,
                    call_id=call_id,
                    phase="tool_artifact_resolution",
                    error_code="tool_artifact_resolution_failed",
                    exc=exc,
                )
                images.clear()
        metadata = observation.get("metadata")
        if isinstance(metadata, dict):
            timings = dict(metadata.get("tool_timing_seconds") or {})
            timings["queue_wait"] = max(0.0, execution_started_at - queue_submitted_at)
            timings["tool_total"] = max(0.0, time.monotonic() - queue_submitted_at)
            metadata["tool_timing_seconds"] = timings
        return observation, images, session_info

    def _ordering_error(
        self,
        state: dict[str, Any],
        binding: VerlWsiSessionBinding,
        runtime_session_id: str,
        parameters: dict[str, Any],
        call_id: str,
    ) -> dict[str, Any] | None:
        if self.tool_name == "navigate_with_keep":
            if state.get("navigation_complete"):
                return error_observation(
                    self.tool_name,
                    call_id,
                    ToolServerError(
                        "navigation_already_completed",
                        "navigate_with_keep may succeed only once in one rollout",
                    ),
                )
            return None
        if not state.get("navigation_complete"):
            return error_observation(
                self.tool_name,
                call_id,
                ToolServerError(
                    "navigation_required",
                    "crop_view requires a successful navigate_with_keep call first",
                ),
            )
        if (
            state.get("runtime_session_id") != runtime_session_id
            or state.get("lineage_session_id") != binding.session_id
        ):
            return error_observation(
                self.tool_name,
                call_id,
                ToolServerError(
                    "session_mismatch", "tool session changed within one rollout"
                ),
            )
        allowed = state.get("view_ids") or []
        if parameters.get("view_id") not in allowed:
            return error_observation(
                self.tool_name,
                call_id,
                ToolServerError(
                    "view_not_found",
                    "view_id was not returned by navigate_with_keep in this rollout",
                ),
            )
        return None

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs,
    ) -> tuple[ToolResponse, float, dict]:
        binding = self._binding(instance_id)
        agent_data = kwargs.get("agent_data")
        runtime_session_id = _runtime_session_id(binding, agent_data)
        call_id = _safe_call_id(self.tool_name, agent_data)
        try:
            validated = validate_tool_arguments(self.tool_name, parameters)
        except ValueError as exc:
            observation = error_observation(
                self.tool_name,
                call_id,
                ToolServerError("invalid_arguments", str(exc)),
            )
            return (
                ToolResponse(text=model_tool_response_text(observation)),
                0.0,
                {
                    "ok": False,
                    "tool_name": self.tool_name,
                    "call_id": call_id,
                    "arguments": None,
                    "schema_ok": False,
                    "error_code": "invalid_arguments",
                },
            )
        state = _agent_state(agent_data)
        ordering_error = self._ordering_error(
            state,
            binding,
            runtime_session_id,
            validated,
            call_id,
        )
        if ordering_error is not None:
            return (
                ToolResponse(text=model_tool_response_text(ordering_error)),
                0.0,
                {
                    "ok": False,
                    "tool_name": self.tool_name,
                    "call_id": call_id,
                    "arguments": validated,
                    "schema_ok": True,
                    "error_code": ordering_error["error"]["code"],
                },
            )
        queue_submitted_at = time.monotonic()
        observation, images, session_info = await _to_thread_quiescent(
            self._tool_executor,
            self._execute_sync,
            binding,
            runtime_session_id,
            validated,
            call_id,
            queue_submitted_at,
        )
        if observation.get("ok") and self.tool_name == "navigate_with_keep":
            views = (observation.get("data") or {}).get("views") or []
            state.clear()
            state.update(
                {
                    "runtime_session_id": runtime_session_id,
                    "lineage_session_id": binding.session_id,
                    "navigation_complete": True,
                    "view_ids": [view["view_id"] for view in views],
                }
            )
        error = observation.get("error") or {}
        metrics = {
            "ok": bool(observation.get("ok")),
            "tool_name": self.tool_name,
            "call_id": call_id,
            "arguments": validated,
            "schema_ok": True,
            "image_count": len(images),
            "error_code": error.get("code"),
            "retryable": bool(error.get("retryable")),
            "runtime_session_id": runtime_session_id,
            "lineage_session_id": binding.session_id,
        }
        metadata = observation.get("metadata")
        if isinstance(metadata, dict):
            metrics["tool_timing_seconds"] = dict(
                metadata.get("tool_timing_seconds") or {}
            )
            metrics["render_cache"] = dict(metadata.get("render_cache") or {})
        if self.tool_name == "navigate_with_keep" and session_info is not None:
            contract = session_info.get("keep_scale_contract", {}).get(
                "feature_contract"
            )
            if isinstance(contract, dict):
                metrics["feature_path"] = session_info["feature_path"]
                metrics["feature_contract"] = contract
        return (
            ToolResponse(
                text=model_tool_response_text(observation),
                image=images,
            ),
            0.0,
            metrics,
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        with self._instances_lock:
            self._instances.pop(instance_id, None)

    def close_rollout(self, agent_data: Any) -> None:
        """Release backend handles for one completed rollout, if it used this tool."""

        with self._server_lock:
            server = self._server
        if server is None:
            return
        state = getattr(agent_data, "extra_fields", {}).get(
            "wsi_runtime_binding_v1", {}
        )
        runtime_session_id = state.get("runtime_session_id")
        if isinstance(runtime_session_id, str) and runtime_session_id:
            try:
                server.close_session(runtime_session_id)
            except ToolServerError as exc:
                if exc.code != "session_not_found":
                    raise


class NavigateWithKeepTool(_WsiBaseTool):
    tool_name = "navigate_with_keep"


class CropViewTool(_WsiBaseTool):
    tool_name = "crop_view"


class RegionForkControlTool(BaseTool):
    """Model-visible host control intercepted by the MAS agent loop."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None):
        canonical_schema = OpenAIFunctionToolSchema.model_validate(
            region_fork_tool_schema()
        )
        if tool_schema is not None and _schema_json(tool_schema) != _schema_json(
            canonical_schema
        ):
            raise ValueError(
                "configured schema for region_fork differs from mas_protocol.py"
            )
        control_config = dict(config)
        if control_config != {"type": "native"}:
            raise ValueError(
                "region_fork host control accepts only config.type=native"
            )
        super().__init__(config=control_config, tool_schema=canonical_schema)

    async def create(
        self, instance_id: str | None = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        del kwargs
        return instance_id or f"verl_region_fork_{uuid.uuid4().hex}", ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs,
    ) -> tuple[ToolResponse, float, dict]:
        del instance_id, parameters, kwargs
        raise RuntimeError(
            "region_fork must be intercepted by MasSftAlignedEvalToolAgentLoop"
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        del instance_id, kwargs
