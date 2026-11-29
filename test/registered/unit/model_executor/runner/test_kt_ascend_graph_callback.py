import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from sglang.srt.hardware_backend.npu.graph_runner import (
    npu_cudagraph_backend as graph_backend,
)
from sglang.srt.layers.moe import kt_ep_wrapper
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestKTAscendGraphCallback(unittest.TestCase):
    def test_native_callback_follows_input_copy_and_preserves_fallback(self):
        for use_native, available, accepted in (
            (True, True, True),
            (True, True, False),
            (True, False, False),
            (False, True, True),
        ):
            with self.subTest(
                use_native=use_native, available=available, accepted=accepted
            ):
                events = Mock()
                launch = events.native
                launch.return_value = accepted
                wrapper = SimpleNamespace(copy_inputs_to_cpu_buffers=events.copy)
                if available:
                    wrapper.launch_pinned_forward_direct_ascend = launch
                stream = SimpleNamespace(npu_stream=11)
                hidden_states = SimpleNamespace(device="npu")
                owners = [] if use_native else None
                token = graph_backend.kt_graph_callback_owners.set(owners)
                try:
                    with (
                        patch.dict(
                            sys.modules,
                            torch_npu=SimpleNamespace(
                                npu=SimpleNamespace(_launch_host_func=events.python)
                            ),
                        ),
                        patch.object(
                            kt_ep_wrapper, "kt_current_stream", return_value=stream
                        ),
                        patch.object(
                            kt_ep_wrapper, "kt_current_stream_handle", return_value=7
                        ),
                        patch.object(kt_ep_wrapper, "_ensure_npu_subscribe_report"),
                    ):
                        kt_ep_wrapper.KTEPWrapperMethod._submit_npu_graph_callback(
                            SimpleNamespace(wrapper=wrapper),
                            hidden_states,
                            "ids",
                            "weights",
                        )
                finally:
                    graph_backend.kt_graph_callback_owners.reset(token)

                expected = [call.copy(hidden_states, "ids", "weights")]
                if use_native and available:
                    expected.append(call.native(hidden_states, 11, owners))
                if not (use_native and available and accepted):
                    expected.append(
                        call.python(
                            stream,
                            kt_ep_wrapper._kt_npu_graph_host_forward,
                            (wrapper, hidden_states, 7),
                        )
                    )
                self.assertEqual(events.mock_calls, expected)

    def test_capture_retires_graph_before_releasing_callback_owners(self):
        events = Mock()
        runner = SimpleNamespace(
            device_module=SimpleNamespace(
                current_device=lambda: 0, synchronize=events.sync
            ),
            model_runner=SimpleNamespace(
                tp_group=SimpleNamespace(barrier=lambda: None)
            ),
        )
        with patch.dict("os.environ", KT_DECODE_FAST_CB="1"):
            backend = graph_backend.NPUCudaGraphBackend(runner)
        key = ShapeKey(1)
        old_owner, new_owner = object(), object()
        captured_owners = [old_owner, new_owner]
        graphs = [events.old_graph, events.new_graph, events.failed_graph]

        def forward():
            owners = graph_backend.kt_graph_callback_owners.get()
            if owners is not None:
                owners.append(captured_owners.pop(0))

        def failed_forward():
            owners = graph_backend.kt_graph_callback_owners.get()
            if owners is not None:
                owners.append(object())
                raise RuntimeError("capture failed")

        def check_old_reset():
            self.assertEqual(backend._kt_callback_owners[key], [old_owner])

        graphs[0].reset.side_effect = check_old_reset
        fake_npu = SimpleNamespace(
            NPUGraph=Mock(side_effect=graphs),
            graph=lambda *args, **kwargs: nullcontext(),
        )
        with (
            patch.dict(sys.modules, torch_npu=SimpleNamespace()),
            patch.object(graph_backend.torch, "npu", fake_npu, create=True),
        ):
            backend.capture_one(key, forward)
            self.assertEqual(backend._kt_callback_owners[key], [old_owner])
            self.assertIsNone(graph_backend.kt_graph_callback_owners.get())
            backend.capture_one(key, forward)
            self.assertEqual(backend._kt_callback_owners[key], [new_owner])
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                backend.capture_one(key, failed_forward)
            self.assertEqual(backend._kt_callback_owners[key], [new_owner])
        graphs[0].reset.assert_called_once_with()
        graphs[2].reset.assert_called_once_with()
        self.assertIsNone(graph_backend.kt_graph_callback_owners.get())

        events.reset_mock()
        backend.cleanup()
        self.assertEqual(events.mock_calls, [call.sync(), call.new_graph.reset()])
        self.assertFalse(backend.can_run(None, key))
        self.assertFalse(backend._kt_callback_owners)


if __name__ == "__main__":
    unittest.main()
