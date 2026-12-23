import type { ServerStatus } from './types';

const GPU_PROVIDERS = ['DML', 'CUDA', 'ROCM', 'CoreML'] as const;

function isGpuProvider(provider: string): boolean {
  return (GPU_PROVIDERS as readonly string[]).includes(provider);
}

function label(provider: string): string {
  switch (provider) {
    case 'none': return 'Idle';
    case 'DML': return 'DirectML';
    case 'ROCM': return 'ROCm';
    default: return provider;
  }
}

// Only completed sessions can claim a device. A provider registered by the
// runtime, or a hardware name from the OS, does not establish that it ran.
export function describeDevices(status: Partial<ServerStatus>) {
  const info = status.pipeline_info;
  const separator = info?.separator_provider || 'none';
  const transcriber = info?.transcriber_provider || 'none';
  const active = info?.provider || 'none';
  const sepFailure = info?.separator_fallback_from || 'none';
  const trFailure = info?.transcriber_fallback_from || 'none';
  const fallback = sepFailure !== 'none' || trFailure !== 'none';
  const stage = (name: string, provider: string, failed: string) =>
    name + ' ' + label(provider) + (failed === 'none' ? '' : ' (after ' + label(failed) + ' failed)');
  const summary = separator === transcriber ? label(separator) :
    'Stems ' + label(separator) + ' · Notes ' + label(transcriber);
  const details = [
    stage('Stems', separator, sepFailure),
    stage('Notes', transcriber, trFailure),
  ];
  let tool = 'ONNX off';
  if (active !== 'none') {
    tool = 'ONNX ' + (
      active === 'mixed'
        ? (separator !== transcriber ? label(separator) + ' / ' + label(transcriber) : label(separator))
        : label(active)
    );
    if (fallback) tool += ' fallback';
  } else if (status.onnx_available) {
    tool = 'ONNX ready';
  } else if (status.onnx_compiled) {
    tool = 'ONNX models missing';
  }
  if (status.onnx_cpu_forced && status.onnx_compiled) {
    details.push('CPU selected by OVERTONE_ONNX_DEVICE');
  } else if (active === 'none' && status.onnx_available && status.onnx_candidate_provider) {
    details.push('Next ONNX preference ' + label(status.onnx_candidate_provider));
  }
  if (status.gpu_device_name && !status.onnx_cpu_forced) {
    details.push('Detected hardware ' + status.gpu_device_name);
  }
  const separatorGpu = isGpuProvider(separator);
  const transcriberGpu = isGpuProvider(transcriber);
  return {
    separator, transcriber, summary, tool, details: details.join(' · '),
    separatorLabel: label(separator),
    separatorGpu,
    transcriberGpu,
    anyGpu: separatorGpu || transcriberGpu,
    tone: fallback ? 'is-warn' : active !== 'none' || status.onnx_available ? 'is-ok' : 'is-off',
  } as const;
}
