"""Replace the default CuTe CUDA-dialect binary before its first launch.

The inspected SDK lowers device data to an LLVM global and owns library loading,
CU attributes, argument adaptation and launch. Re-JIT only that host IR after
replacing its matched binary data; device compilation is never invoked here.
"""
from __future__ import annotations

import ctypes

from cutlass._mlir import ir
from cutlass.cutlass_dsl import CuTeDSL
from cutlass.cutlass_dsl.cuda_jit_executor import CudaDialectJitCompiledFunction

from .elf import elf_function_names


def bind_transformed_cute(compiled: CudaDialectJitCompiledFunction, selected_function: str,
                          replacement: bytes) -> dict[str, object]:
    """Retain the SDK launch program while changing its embedded device image."""
    if (not isinstance(compiled, CudaDialectJitCompiledFunction)
            or compiled.jit_module is not None or compiled.ir_module is None):
        raise ValueError('Bind a default CUDA-dialect JIT function before its first launch')
    if compiled.artifacts is None or not isinstance(compiled.artifacts.CUBIN, bytes):
        raise ValueError('Compile with --keep-cubin so the actual source image is available')
    source = compiled.artifacts.CUBIN
    source_functions = elf_function_names(source)
    replacement_functions = elf_function_names(replacement)
    if (selected_function not in compiled.kernel_info or selected_function not in source_functions
            or set(source_functions) != set(replacement_functions)):
        raise ValueError(f'Actual function identities differ: selected={selected_function!r}; '
                         f'SDK keys={list(compiled.kernel_info)!r}; source ELF={source_functions!r}; '
                         f'replacement ELF={replacement_functions!r}')

    with compiled.ir_module.context:
        rewritten = ir.Module.parse(str(compiled.ir_module))
        matched: list[tuple[ir.Operation, bytes]] = []
        binary_globals: list[dict[str, object]] = []
        for operation in rewritten.body.operations:
            if operation.name != 'llvm.mlir.global' or 'value' not in operation.attributes:
                continue
            attribute = operation.attributes['value']
            if not isinstance(attribute, ir.StringAttr):
                continue
            blob = ir.StringAttr(attribute).value_bytes
            name = ir.StringAttr(operation.attributes['sym_name']).value
            binary_globals.append({'name': name, 'bytes': len(blob), 'prefix': blob[:8].hex()})
            if source in blob:
                matched.append((operation.operation, blob))
            else:
                pass
        if len(matched) != 1:
            raise ValueError(f'Expected one actual compiled-image LLVM global; matches={len(matched)}; '
                             f'globals={binary_globals!r}; source_bytes={len(source)}')
        binary_global, original_blob = matched[0]
        binary_name = ir.StringAttr(binary_global.attributes['sym_name']).value
        # cudaLibraryLoadData accepts raw cubin as well as fatbin. Keeping its
        # existing generated call avoids constructing or rewriting fatbin headers.
        # https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__LIBRARY.html
        binary_global.attributes['value'] = ir.StringAttr.get(replacement)
        binary_global.attributes['global_type'] = ir.TypeAttr.get(
            ir.Type.parse(f'!llvm.array<{len(replacement)} x i8>'))
        rewritten.operation.verify()

    # This is the same host-only JIT seam used by SDK cache hits. Its CUDA
    # dialect .to() continues to call the generated init/load routines and apply
    # the original CU attributes. No external kernel-pointer slots are added.
    owner = CuTeDSL._get_dsl()
    engine = owner.compiler_provider.jit(rewritten, shared_libs=owner.get_shared_libs())
    capi_func = owner._lookup_jit_entry(engine, compiled.function_name)
    capi_func.restype = ctypes.c_int32
    compiled.ir_module = rewritten
    compiled.engine = engine
    compiled.capi_func = capi_func
    compiled.artifacts.CUBIN = replacement
    return {'selected_function': selected_function, 'loaded_gpu_functions': source_functions,
            'binary_global': binary_name, 'original_container_bytes': len(original_blob),
            'original_cubin_bytes': len(source), 'replacement_cubin_bytes': len(replacement),
            'loader_input': 'raw cubin accepted by the original SDK cudaLibraryLoadData call',
            'host_program': 'same lowered LLVM program, CU attributes and execution_args; host JIT only',
            'device_recompiled': False,
            'scope': 'Default CUDA-dialect replacement; actual finalbody/output/record witness required'}
