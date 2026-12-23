export interface PitchBendPoint {
  time_sec?: number;
  cents: number;
}

export interface TabNote {
  string_number: number;
  fret: number;
  midi_pitch: number;
  tick: number;
  duration_ticks: number;
  velocity: number;
  pitch_bends?: PitchBendPoint[];
  instrument?: string;
}

export interface QuantizedNote {
  midi_pitch: number;
  start_tick: number;
  duration_ticks: number;
  velocity: number;
  tie_start?: boolean;
  tie_stop?: boolean;
  is_chord?: boolean;
}

export interface ScoreNoteEvent {
  midi_pitch: number;
  note_name?: string;
  start_sec: number;
  end_sec: number;
  velocity?: number;
  confidence?: number;
  instrument?: string;
  pitch_bends?: PitchBendPoint[];
}

export interface KeyInfo {
  root_pitch_class?: number;
  tonic_pitch_class?: number;
  is_minor?: boolean;
  fifths?: number;
  correlation?: number;
  name?: string;
}

export interface ChordInfo {
  symbol: string;
  start_sec?: number;
  end_sec?: number;
  tick?: number;
  root_pitch_class?: number;
  bass_pitch_class?: number;
  quality?: string;
  confidence?: number;
}

export interface VocalPhrase {
  start_sec: number;
  end_sec: number;
}

export interface LyricLine {
  time_sec: number;
  end_sec?: number;
  text: string;
}

export interface LyricsResponse {
  ok: boolean;
  session_rev: number;
  lines: LyricLine[];
  vocal_phrases: VocalPhrase[];
}

export interface ProgressSnapshot {
  ok: boolean;
  active: boolean;
  percent: number;
  stage: string;
  kind: string;
  elapsed_sec: number;
  seq: number;
}

export interface PipelineInfo {
  fft_size?: number;
  hop_size?: number;
  sample_rate?: number;
  separator?: string;
  transcriber?: string;
  provider?: string;
  separator_provider?: string;
  transcriber_provider?: string;
  separator_fallback_from?: string;
  transcriber_fallback_from?: string;
  gpu_device_name?: string;
  note_count?: number;
  active_stems_count?: number;
}

export interface ScoreData {
  title: string;
  separator_name?: string;
  transcriber_name?: string;
  fallback_note?: string;
  tempo_bpm: number;
  divisions: number;
  beats_per_measure: number;
  beat_type: number;
  total_ticks: number;
  duration_sec: number;
  tuning_name: string;
  open_midi: number[];
  max_fret: number;
  beats_sec: number[];
  key: KeyInfo | null;
  chords: ChordInfo[];
  notes?: ScoreNoteEvent[];
  quantized_notes?: QuantizedNote[];
  tab_notes: TabNote[];
  vocal_phrases?: VocalPhrase[];
  stem_presence?: Record<string, boolean>;
  detected_stems?: string[];
  pipeline_info?: PipelineInfo;
}

export interface StemMetric {
  name: string;
  energy_ratio: number;
  db_fs: number;
  spectrum_db: number[];
  detected?: boolean;
}

export interface DominantFreq {
  freq_hz: number;
  note_name: string;
  nearest_midi: number;
  cents_error: number;
  db_fs: number;
}

export interface ActiveNote {
  midi_pitch: number;
  note_name: string;
  freq_hz: number;
  is_active_now: boolean;
}

export interface AnalysisSnapshot {
  track_title?: string;
  time_sec?: number;
  total_duration_sec?: number;
  tempo_bpm?: number;
  reference_a4_hz?: number;
  db_fs?: number;
  key?: KeyInfo;
  chord?: ChordInfo;
  waveform_peaks?: number[];
  spectrum?: {
    fft_db: number[];
    min_hz?: number;
    max_hz?: number;
  };
  decomposition?: {
    harmonic_ratio: number;
    percussive_ratio: number;
    noise_ratio: number;
    spectral_flatness: number;
    stems: StemMetric[];
  };
  dominant_freqs?: DominantFreq[];
  active_notes?: ActiveNote[];
}

export interface ServerStatus {
  spotify_url?: string;
  caption_engine?: boolean;
  caption_english_only?: boolean;
  session_rev: number;
  active_track_id?: string;
  track_title: string;
  artist?: string;
  album?: string;
  thumbnail_url?: string;
  source_url?: string;
  provider?: string;
  duration_sec: number;
  sample_rate: number;
  channels?: number;
  bpm: number;
  instrument: string;
  separator: string;
  transcriber: string;
  fallback_note?: string;
  stems?: string[];
  detected_stems?: string[];
  stem_presence?: Record<string, boolean>;
  pipeline_info?: PipelineInfo;
  ffmpeg_available?: boolean;
  ytdlp_allowed?: boolean;
  ytdlp_available?: boolean;
  auto_detected_ytdlp?: boolean;
  auto_detected_ffmpeg?: boolean;
  onnx_available?: boolean;
  onnx_compiled?: boolean;
  onnx_sep_available?: boolean;
  onnx_sep_model_found?: boolean;
  onnx_transcribe_available?: boolean;
  onnx_transcribe_model_found?: boolean;
  onnx_provider?: string;
  onnx_candidate_provider?: string;
  onnx_cpu_forced?: boolean;
  onnx_providers?: string[];
  onnx_gpu_available?: boolean;
  gpu_device_name?: string;
  supported_providers?: string[];
}

export interface TrackSummary {
  spotify_url?: string;
  id: string;
  title: string;
  artist?: string;
  album?: string;
  thumbnail_url?: string;
  source_url?: string;
  provider?: string;
  duration_sec: number;
  bpm: number;
  key?: string;
  instrument: string;
  separator: string;
  transcriber: string;
}

export interface TracksResponse {
  ok: boolean;
  active_id: string;
  tracks: TrackSummary[];
}

export interface ImportUrlLink {
  label: string;
  url: string;
}

export interface ImportUrlResponse {
  ok?: boolean;
  kind?: string;
  code?: string;
  provider?: string;
  query?: string;
  title?: string;
  artist?: string;
  album?: string;
  thumbnail_url?: string;
  source_url?: string;
  official_url?: string;
  youtube_search_url?: string;
  supports_live_tab_capture?: boolean;
  search_links?: ImportUrlLink[];
  message?: string;
  error?: string;
  session_rev?: number;
  active_track_id?: string;
  track_title?: string;
  duration_sec?: number;
  sample_rate?: number;
  channels?: number;
  bpm?: number;
  instrument?: string;
  separator?: string;
  transcriber?: string;
  fallback_note?: string;
  stems?: string[];
  detected_stems?: string[];
  stem_presence?: Record<string, boolean>;
  pipeline_info?: PipelineInfo;
  ffmpeg_available?: boolean;
  ytdlp_allowed?: boolean;
  ytdlp_available?: boolean;
  auto_detected_ytdlp?: boolean;
  auto_detected_ffmpeg?: boolean;
  onnx_available?: boolean;
  onnx_compiled?: boolean;
  onnx_sep_available?: boolean;
  onnx_sep_model_found?: boolean;
  onnx_transcribe_available?: boolean;
  onnx_transcribe_model_found?: boolean;
  onnx_provider?: string;
  onnx_candidate_provider?: string;
  onnx_cpu_forced?: boolean;
  onnx_providers?: string[];
  onnx_gpu_available?: boolean;
  gpu_device_name?: string;
  supported_providers?: string[];
}

export type ScoreViewMode = 'both' | 'sheet' | 'tab' | 'hidden';
