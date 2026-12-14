<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import type { InferenceResult, LabelsConfig, ModelStatus, SampleItem } from '../types/marslens';
import { fileOrUrlToTensor } from '../services/preprocess';
import { runModel, runOcclusionSensitivity } from '../services/modelService';

const props = defineProps<{
  labels: LabelsConfig;
  samples: SampleItem[];
  modelStatus: ModelStatus;
  selectedSampleId: string | null;
}>();

const confidenceFloor = ref(0.45);
const isDragging = ref(false);
const isRunning = ref(false);
const errorMessage = ref<string | null>(null);

const previewUrl = ref<string | null>(null);
const activeTensor = ref<Float32Array | null>(null);
const activeSample = ref<SampleItem | null>(null);
const imageLabel = ref<string>('No image loaded');
const result = ref<InferenceResult | null>(null);

const showMathDrawer = ref(false);
const showOcclusion = ref(false);
const occlusionOpacity = ref(0.55);
const isComputingOcclusion = ref(false);
const occlusionGrid = ref<number[][] | null>(null);
const occlusionMs = ref<number>(0);

const fileInputRef = ref<HTMLInputElement | null>(null);

const sampleThumbnails = computed(() => {
  const map: Record<string, string> = {};
  for (const s of props.samples) {
    map[s.id] = `/samples/${s.filename}`;
  }
  return map;
});

const topPrediction = computed(() => result.value?.predictions[0] ?? null);
const top3Predictions = computed(() => result.value?.predictions.slice(0, 3) ?? []);

const isUncertain = computed(() => {
  if (!topPrediction.value) return false;
  return topPrediction.value.probability < confidenceFloor.value;
});

const verdictLabel = computed(() => {
  if (!topPrediction.value) return '';
  return isUncertain.value ? 'Uncertain' : topPrediction.value.name;
});

const isSampleCorrect = computed(() => {
  if (!activeSample.value || !topPrediction.value) return null;
  return topPrediction.value.id === activeSample.value.true_id;
});

async function classifySource(source: File | string, label: string, sampleMeta: SampleItem | null = null) {
  errorMessage.value = null;
  isRunning.value = true;
  occlusionGrid.value = null;
  activeSample.value = sampleMeta;
  imageLabel.value = label;

  try {
    const { tensor, previewUrl: url } = await fileOrUrlToTensor(source, props.labels);
    previewUrl.value = url;
    activeTensor.value = tensor;
    result.value = await runModel(tensor, props.labels, 1);

    if (showOcclusion.value) {
      await computeOcclusion();
    }
  } catch (err) {
    errorMessage.value = err instanceof Error ? err.message : 'Classification failed.';
  } finally {
    isRunning.value = false;
  }
}

function handleFileSelection(files: FileList | null | undefined) {
  if (!files || files.length === 0) return;
  const file = files[0];
  if (!file.type.startsWith('image/')) {
    errorMessage.value = `Unsupported file type "${file.type || 'unknown'}". Upload a PNG, JPEG, or WebP image.`;
    return;
  }
  if (file.size > 25 * 1024 * 1024) {
    errorMessage.value = 'File exceeds 25 MB limit. Choose a smaller terrain crop.';
    return;
  }
  classifySource(file, file.name, null);
}

function handleDrop(e: DragEvent) {
  isDragging.value = false;
  handleFileSelection(e.dataTransfer?.files);
}

function handlePaste(e: ClipboardEvent) {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      const file = item.getAsFile();
      if (file) {
        classifySource(file, 'Clipboard image', null);
        break;
      }
    }
  }
}

function selectSample(sample: SampleItem) {
  const src = sampleThumbnails.value[sample.id];
  classifySource(src, sample.filename, sample);
}

async function computeOcclusion() {
  if (!activeTensor.value || !topPrediction.value) return;
  isComputingOcclusion.value = true;
  try {
    const out = await runOcclusionSensitivity(
      activeTensor.value,
      topPrediction.value.id,
      topPrediction.value.probability,
      props.labels
    );
    occlusionGrid.value = out.heatmap;
    occlusionMs.value = out.elapsedMs;
  } finally {
    isComputingOcclusion.value = false;
  }
}

watch(showOcclusion, async (enabled) => {
  if (enabled && !occlusionGrid.value && activeTensor.value) {
    await computeOcclusion();
  }
});

watch(
  () => props.selectedSampleId,
  (id) => {
    if (!id) return;
    const found = props.samples.find((s) => s.id === id);
    if (found) selectSample(found);
  }
);

onMounted(() => {
  window.addEventListener('paste', handlePaste);
  if (props.selectedSampleId) {
    const found = props.samples.find((s) => s.id === props.selectedSampleId);
    if (found) {
      selectSample(found);
      return;
    }
  }
  if (props.samples.length > 0) {
    selectSample(props.samples[0]);
  }
});

onUnmounted(() => {
  window.removeEventListener('paste', handlePaste);
});
</script>

<template>
  <div class="grid grid-cols-1 gap-6 lg:grid-cols-12">
    <!-- Left Column: Dropzone + Sample Gallery -->
    <div class="space-y-6 lg:col-span-6">
      <section
        :aria-busy="isRunning"
        class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70"
      >
        <div class="mb-3 flex items-center justify-between">
          <h2 class="font-mono-tabular text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            01 / Input Telemetry
          </h2>
          <span class="font-mono-tabular text-[11px] text-zinc-500">224×224 Grayscale NCHW</span>
        </div>

        <div
          role="button"
          tabindex="0"
          aria-label="Upload or drop a Mars HiRISE image"
          class="flex cursor-pointer flex-col items-center justify-center border border-dashed p-6 text-center transition focus-visible:outline-2 focus-visible:outline-amber-500"
          :class="
            isDragging
              ? 'border-amber-500 bg-amber-500/10'
              : 'border-zinc-400 bg-zinc-50 hover:border-amber-500 dark:border-zinc-700 dark:bg-zinc-950'
          "
          @dragover.prevent="isDragging = true"
          @dragleave.prevent="isDragging = false"
          @drop.prevent="handleDrop"
          @click="fileInputRef?.click()"
          @keydown.enter.prevent="fileInputRef?.click()"
          @keydown.space.prevent="fileInputRef?.click()"
        >
          <input
            ref="fileInputRef"
            type="file"
            accept="image/*"
            capture="environment"
            class="hidden"
            @change="handleFileSelection(($event.target as HTMLInputElement).files)"
          />
          <p class="text-sm font-medium">Drop a HiRISE terrain crop here, click to browse, or press Ctrl+V</p>
          <p class="mt-1 font-mono-tabular text-xs text-zinc-500 dark:text-zinc-400">
            Supports PNG, JPEG, WebP · Inference runs locally in your browser
          </p>
        </div>

        <div
          v-if="errorMessage"
          role="alert"
          class="mt-3 border border-red-500/50 bg-red-500/10 px-3 py-2 font-mono-tabular text-xs text-red-600 dark:text-red-300"
        >
          {{ errorMessage }}
        </div>
      </section>

      <!-- Sample Gallery -->
      <section
        :aria-busy="isRunning"
        class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70"
      >
        <div class="mb-3 flex items-center justify-between">
          <h2 class="font-mono-tabular text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            02 / Held-Out Test Tiles ({{ samples.length }})
          </h2>
          <span class="font-mono-tabular text-[11px] text-zinc-500">Click any tile to run</span>
        </div>

        <div class="grid max-h-[360px] grid-cols-4 gap-2 overflow-y-auto pr-1 sm:grid-cols-6">
          <button
            v-for="sample in samples"
            :key="sample.id"
            type="button"
            class="group relative overflow-hidden border text-left transition focus-visible:outline-2 focus-visible:outline-amber-500"
            :class="
              activeSample?.id === sample.id
                ? 'border-amber-500 ring-1 ring-amber-500'
                : 'border-zinc-300 hover:border-amber-500 dark:border-zinc-800'
            "
            :title="`True label: ${sample.true_label}`"
            @click="selectSample(sample)"
          >
            <img
              :src="sampleThumbnails[sample.id]"
              :alt="`HiRISE sample of ${sample.true_label}`"
              class="aspect-square w-full object-cover grayscale"
              loading="lazy"
            />
            <span class="block truncate bg-zinc-950/85 px-1 py-0.5 font-mono-tabular text-[9px] text-zinc-200">
              {{ sample.true_label }}
            </span>
          </button>
        </div>
      </section>
    </div>

    <!-- Right Column: Viewport + Classification Readout -->
    <div class="space-y-6 lg:col-span-6">
      <section
        :aria-busy="isRunning"
        class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70"
      >
        <div class="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 class="font-mono-tabular text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            03 / Survey Readout
          </h2>
          <span v-if="result" class="font-mono-tabular text-[11px] text-zinc-500">
            {{ result.elapsedMs.toFixed(1) }} ms · {{ imageLabel }}
          </span>
        </div>

        <div class="grid grid-cols-1 gap-4 sm:grid-cols-12">
          <!-- Image + Occlusion Heatmap Overlay -->
          <div class="sm:col-span-5">
            <div class="relative aspect-square w-full overflow-hidden border border-zinc-300 bg-zinc-950 dark:border-zinc-700">
              <img
                v-if="previewUrl"
                :src="previewUrl"
                :alt="imageLabel"
                class="h-full w-full object-cover grayscale"
              />
              <!-- 7x7 Occlusion Sensitivity Grid Overlay -->
              <div
                v-if="showOcclusion && occlusionGrid"
                class="pointer-events-none absolute inset-0 grid grid-cols-7 grid-rows-7"
                :style="{ opacity: occlusionOpacity }"
              >
                <template v-for="(row, rIdx) in occlusionGrid" :key="rIdx">
                  <div
                    v-for="(val, cIdx) in row"
                    :key="`${rIdx}-${cIdx}`"
                    :style="{
                      backgroundColor: `rgba(245, 158, 11, ${Math.min(0.95, val * 0.95)})`,
                    }"
                  />
                </template>
              </div>
              <div
                v-if="isComputingOcclusion"
                class="absolute inset-0 flex items-center justify-center bg-zinc-950/75 font-mono-tabular text-xs text-amber-400"
              >
                Running 49-patch batch...
              </div>
            </div>

            <!-- Occlusion Controls -->
            <div class="mt-2.5 space-y-2 border border-zinc-200 bg-zinc-50 p-2.5 dark:border-zinc-800 dark:bg-zinc-950">
              <label class="flex cursor-pointer items-center justify-between text-xs font-medium">
                <span>Where the model looked</span>
                <input
                  v-model="showOcclusion"
                  type="checkbox"
                  class="h-4 w-4 accent-amber-500"
                />
              </label>
              <div v-if="showOcclusion" class="space-y-1">
                <div class="flex justify-between font-mono-tabular text-[10px] text-zinc-500">
                  <span>Heatmap opacity</span>
                  <span>{{ Math.round(occlusionOpacity * 100) }}% ({{ occlusionMs.toFixed(0) }} ms)</span>
                </div>
                <input
                  v-model.number="occlusionOpacity"
                  type="range"
                  min="0.1"
                  max="0.95"
                  step="0.05"
                  class="w-full accent-amber-500"
                />
              </div>
            </div>
          </div>

          <!-- Predictions & Confidence Floor -->
          <div class="flex flex-col justify-between space-y-4 sm:col-span-7">
            <div v-if="topPrediction">
              <div class="flex flex-wrap items-center gap-2">
                <span class="font-mono-tabular text-[11px] uppercase tracking-wider text-zinc-500">Verdict</span>
                <span
                  v-if="activeSample"
                  class="font-mono-tabular border px-1.5 py-0.5 text-[10px] uppercase"
                  :class="
                    isSampleCorrect
                      ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-500'
                      : 'border-red-500/40 bg-red-500/10 text-red-400'
                  "
                >
                  True: {{ activeSample.true_label }} ({{ isSampleCorrect ? 'Match' : 'Mismatch' }})
                </span>
              </div>

              <div class="mt-1 flex items-baseline justify-between gap-2">
                <h3
                  class="text-2xl font-bold capitalize tracking-tight"
                  :class="isUncertain ? 'text-amber-500' : ''"
                >
                  {{ verdictLabel }}
                </h3>
                <span class="font-mono-tabular text-lg font-semibold text-amber-500">
                  {{ (topPrediction.probability * 100).toFixed(1) }}%
                </span>
              </div>
              <p class="mt-1 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
                {{
                  isUncertain
                    ? `Top probability (${(topPrediction.probability * 100).toFixed(1)}%) sits below your ${(confidenceFloor * 100).toFixed(0)}% confidence floor.`
                    : topPrediction.description
                }}
              </p>

              <!-- Top-3 Bars -->
              <div class="mt-4 space-y-2.5">
                <div v-for="item in top3Predictions" :key="item.id">
                  <div class="flex justify-between font-mono-tabular text-xs">
                    <span class="capitalize">{{ item.name }}</span>
                    <span>{{ (item.probability * 100).toFixed(2) }}%</span>
                  </div>
                  <div class="mt-1 h-2 w-full bg-zinc-200 dark:bg-zinc-800">
                    <div
                      class="h-full bg-amber-500 transition-all duration-200"
                      :style="{ width: `${Math.max(2, item.probability * 100)}%` }"
                    />
                  </div>
                </div>
              </div>
            </div>

            <!-- Confidence Floor Slider -->
            <div class="border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-800 dark:bg-zinc-950">
              <div class="flex items-center justify-between font-mono-tabular text-xs">
                <label for="conf-floor" class="font-medium">Confidence floor</label>
                <span class="text-amber-500">{{ (confidenceFloor * 100).toFixed(0) }}%</span>
              </div>
              <input
                id="conf-floor"
                v-model.number="confidenceFloor"
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                class="mt-1.5 w-full accent-amber-500"
              />
              <p class="mt-1 text-[11px] text-zinc-500 dark:text-zinc-400">
                Predictions below this threshold are flagged as Uncertain rather than forced into a terrain class.
              </p>
            </div>
          </div>
        </div>

        <!-- Collapsible "How the number was made" Drawer -->
        <div v-if="result" class="mt-4 border-t border-zinc-200 pt-3 dark:border-zinc-800">
          <button
            type="button"
            class="flex w-full items-center justify-between font-mono-tabular text-xs font-medium text-zinc-600 hover:text-amber-500 dark:text-zinc-400"
            @click="showMathDrawer = !showMathDrawer"
          >
            <span>How the number was made (raw logits → softmax → argmax)</span>
            <span>{{ showMathDrawer ? '−' : '+' }}</span>
          </button>

          <div v-if="showMathDrawer" class="mt-3 overflow-x-auto">
            <table class="w-full border-collapse font-mono-tabular text-xs">
              <thead>
                <tr class="border-b border-zinc-300 text-left text-[11px] text-zinc-500 dark:border-zinc-800">
                  <th class="py-1.5 pr-3">Class</th>
                  <th class="py-1.5 pr-3 text-right">Raw Logit (z)</th>
                  <th class="py-1.5 pr-3 text-right">Softmax P(y|x)</th>
                  <th class="py-1.5 text-right">Rank</th>
                </tr>
              </thead>
              <tbody>
                <tr
                  v-for="(pred, idx) in result.predictions"
                  :key="pred.id"
                  class="border-b border-zinc-200/70 dark:border-zinc-800/70"
                  :class="idx === 0 ? 'text-amber-500 font-semibold' : ''"
                >
                  <td class="py-1.5 pr-3 capitalize">{{ pred.name }}</td>
                  <td class="py-1.5 pr-3 text-right">{{ pred.logit.toFixed(4) }}</td>
                  <td class="py-1.5 pr-3 text-right">{{ (pred.probability * 100).toFixed(3) }}%</td>
                  <td class="py-1.5 text-right">{{ idx === 0 ? 'argmax' : `#${idx + 1}` }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  </div>
</template>