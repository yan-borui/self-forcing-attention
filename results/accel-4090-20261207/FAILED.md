# 启动检查记录

## SageAttention 1.0.6 和 Inductor 首次合图失败，已通过单块复核

~~~text
2026-12-07T23:55:43+08:00
Filesystem      Size  Used Avail Use% Mounted on
/dev/vda1       196G  157G   30G  85% /
/dev/vdb        196G  125G   69G  65% /data
name, memory.total [MiB], memory.used [MiB], utilization.gpu [%], temperature.gpu
NVIDIA GeForce RTX 4090, 23028 MiB, 15 MiB, 12 %, 38
pid, used_gpu_memory [MiB]
python /data/accel-4090-20261207/ops/check_kv.py
Waiting for the RTX 4090 lock
Traceback (most recent call last):
  File "/data/accel-4090-20261207/ops/check_kv.py", line 48, in <module>
    main()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/utils/_contextlib.py", line 120, in decorate_context
    return func(*args, **kwargs)
  File "/data/accel-4090-20261207/ops/check_kv.py", line 28, in main
    output, k_new, v_new = compiled(
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_dynamo/eval_frame.py", line 375, in __call__
    return super().__call__(*args, **kwargs)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/nn/modules/module.py", line 1773, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/nn/modules/module.py", line 1784, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_dynamo/eval_frame.py", line 749, in compile_wrapper
    raise e.remove_dynamo_frames() from None  # see TORCHDYNAMO_VERBOSE=1
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/compile_fx.py", line 923, in _compile_fx_inner
    raise InductorError(e, currentframe()).with_traceback(
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/compile_fx.py", line 907, in _compile_fx_inner
    mb_compiled_graph = fx_codegen_and_compile(
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/compile_fx.py", line 1578, in fx_codegen_and_compile
    return scheme.codegen_and_compile(gm, example_inputs, inputs_to_check, graph_kwargs)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/compile_fx.py", line 1456, in codegen_and_compile
    compiled_module = graph.compile_to_module()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/graph.py", line 2293, in compile_to_module
    return self._compile_to_module()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/graph.py", line 2299, in _compile_to_module
    self.codegen_with_cpp_wrapper() if self.cpp_wrapper else self.codegen()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/graph.py", line 2234, in codegen
    self._update_scheduler()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/graph.py", line 2228, in _update_scheduler
    self.scheduler = Scheduler(self.operations)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/scheduler.py", line 2025, in __init__
    self._init(nodes)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/scheduler.py", line 2091, in _init
    self.compute_ancestors()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/_inductor/scheduler.py", line 2574, in compute_ancestors
    ancestors |= name_to_ancestors[dep_node_name]
torch._inductor.exc.InductorError: KeyError: 'op11'

Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo"

2026-12-07T23:56:05+08:00
exit=1
~~~

## 原始 CPU 加载路径的两条冷启动检查达到 300 秒上限，已终止并跳过

~~~text
2026-12-07T23:57:14+08:00
Filesystem      Size  Used Avail Use% Mounted on
/dev/vda1       196G  157G   30G  85% /
/dev/vdb        196G  125G   69G  65% /data
name, memory.total [MiB], memory.used [MiB], utilization.gpu [%], temperature.gpu
NVIDIA GeForce RTX 4090, 23028 MiB, 15 MiB, 0 %, 34
pid, used_gpu_memory [MiB]
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python accel/run_batch.py --presets stacked_balanced_sage --max_prompts 2 --seed 2026 --num_output_frames 51 --warmup_runs 0 --output_root /data/accel-4090-20261207/attempts/pilot --skip_existing
Waiting for the RTX 4090 lock
Loading Wan2.1 + Self Forcing weights once for 1 presets x 2 prompts...
KV inference with 3 frames per block

================ PRESET: stacked_balanced_sage ================
2026-12-08T00:02:15+08:00
exit=124
~~~
