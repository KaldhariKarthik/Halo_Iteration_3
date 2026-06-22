import numpy as np
import time
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

engine_path = 'models/hitnet_sf_finalpass_360x640.engine'
with open(engine_path, 'rb') as f:
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())

context = engine.create_execution_context()
stream = cuda.Stream()

inputs, outputs = [], []
for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)
    dtype = trt.nptype(engine.get_tensor_dtype(name))
    shape = engine.get_tensor_shape(name)
    size = int(np.prod(shape))
    host = cuda.pagelocked_empty(size, dtype)
    device = cuda.mem_alloc(host.nbytes)
    if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
        inputs.append({'name': name, 'host': host, 'device': device})
    else:
        outputs.append({'name': name, 'host': host, 'device': device})

# Warmup
for _ in range(10):
    for inp in inputs:
        cuda.memcpy_htod(inp['device'], inp['host'])
        context.set_tensor_address(inp['name'], int(inp['device']))
    for out in outputs:
        context.set_tensor_address(out['name'], int(out['device']))
    context.execute_async_v3(stream.handle)
    stream.synchronize()

# Benchmark
times = []
for _ in range(30):
    t0 = time.time()
    for inp in inputs:
        cuda.memcpy_htod_async(inp['device'], inp['host'], stream)
    context.execute_async_v3(stream.handle)
    for out in outputs:
        cuda.memcpy_dtoh_async(out['host'], out['device'], stream)
    stream.synchronize()
    times.append(time.time() - t0)

print(f'HITNet: {np.mean(times)*1000:.1f}ms = {1000/np.mean(times)/1000:.1f} FPS')
