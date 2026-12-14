<script setup lang="ts">
import { onMounted, ref } from 'vue';
import ClassifyView from './components/ClassifyView.vue';
import ModelView from './components/ModelView.vue';
import FieldGuideView from './components/FieldGuideView.vue';
import AboutView from './components/AboutView.vue';
import { useTheme } from './composables/useTheme';
import { useMarsLensData } from './composables/useMarsLensData';
import { initModel } from './services/modelService';
import type { ModelStatus } from './types/marslens';

type TabId = 'classify' | 'model' | 'guide' | 'about';

const activeTab = ref<TabId>('classify');
const selectedSampleId = ref<string | null>(null);

const { isDark, toggleTheme } = useTheme();
const { labels, metrics, samples, dataError, isLoadingData, loadAllData } = useMarsLensData();

const modelStatus = ref<ModelStatus>({
  state: 'idle',
  progress: 0,
  message: 'Initializing...',
  backend: 'wasm',
});

const tabs: { id: TabId; label: string }[] = [
  { id: 'classify', label: 'Classify' },
  { id: 'model', label: 'Model' },
  { id: 'guide', label: 'Field Guide' },
  { id: 'about', label: 'About' },
];

function handleJumpToSample(sampleId: string) {
  selectedSampleId.value = sampleId;
  activeTab.value = 'classify';
}

onMounted(async () => {
  await loadAllData();

  // Lazy-load onnxruntime-web and marslens.onnx after first paint
  requestAnimationFrame(() => {
    setTimeout(async () => {
      modelStatus.value = {
        ...modelStatus.value,
        state: 'loading',
        progress: 5,
        message: 'Loading inference runtime...',
      };
      const status = await initModel(labels.value ?? undefined, (progress, message) => {
        modelStatus.value = {
          ...modelStatus.value,
          state: 'loading',
          progress,
          message,
        };
      });
      modelStatus.value = status;
    }, 50);
  });
});
</script>

<template>
  <div class="min-h-screen bg-zinc-100 text-zinc-900 transition-colors dark:bg-zinc-950 dark:text-zinc-100">
    <!-- Mission-Control Header -->
    <header class="border-b border-zinc-300 bg-white dark:border-zinc-800 dark:bg-zinc-900/90">
      <div class="mx-auto max-w-7xl px-4 py-3 sm:px-6">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div class="flex items-center gap-2.5">
              <span class="inline-block h-2.5 w-2.5 bg-amber-500" aria-hidden="true" />
              <h1 class="text-lg font-bold tracking-tight sm:text-xl">MarsLens</h1>
              <span class="font-mono-tabular border border-zinc-300 px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-zinc-500 dark:border-zinc-700 dark:text-zinc-400">
                HiRISE v3.2
              </span>
            </div>
            <p class="mt-0.5 text-xs text-zinc-600 dark:text-zinc-400">
              A terrain classifier trained on NASA/JPL HiRISE orbital imagery.
            </p>
          </div>

          <div class="flex items-center gap-2.5">
            <!-- Model Runtime Status Pill -->
            <div
              class="flex items-center gap-2 border border-zinc-300 bg-zinc-50 px-2.5 py-1 font-mono-tabular text-[11px] dark:border-zinc-700 dark:bg-zinc-950"
              :title="modelStatus.message"
            >
              <span
                class="inline-block h-2 w-2 rounded-full"
                :class="{
                  'bg-emerald-500': modelStatus.state === 'ready',
                  'bg-amber-500 animate-pulse': modelStatus.state === 'loading' || modelStatus.state === 'idle',
                  'bg-red-500': modelStatus.state === 'error',
                }"
              />
              <span class="hidden sm:inline">{{ modelStatus.message }}</span>
              <span class="sm:hidden">
                {{ modelStatus.state === 'ready' ? 'ONNX' : modelStatus.state === 'error' ? 'ERR' : `${modelStatus.progress}%` }}
              </span>
            </div>

            <!-- Theme Toggle -->
            <button
              type="button"
              class="border border-zinc-300 bg-zinc-50 p-1.5 text-zinc-700 transition hover:border-amber-500 hover:text-amber-500 focus-visible:outline-2 focus-visible:outline-amber-500 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-300"
              :aria-label="isDark ? 'Switch to light theme' : 'Switch to dark theme'"
              @click="toggleTheme"
            >
              <svg
                v-if="isDark"
                xmlns="http://www.w3.org/2000/svg"
                class="h-4 w-4"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
              >
                <circle cx="12" cy="12" r="4" />
                <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
              </svg>
              <svg
                v-else
                xmlns="http://www.w3.org/2000/svg"
                class="h-4 w-4"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
              >
                <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />
              </svg>
            </button>
          </div>
        </div>

        <!-- Lazy-load progress bar -->
        <div
          v-if="modelStatus.state === 'loading'"
          class="mt-2 h-0.5 w-full overflow-hidden bg-zinc-200 dark:bg-zinc-800"
        >
          <div
            class="h-full bg-amber-500 transition-all duration-200"
            :style="{ width: `${modelStatus.progress}%` }"
          />
        </div>

        <!-- Navigation Tabs -->
        <nav class="mt-3 flex gap-1 overflow-x-auto border-t border-zinc-200 pt-2 dark:border-zinc-800" aria-label="Primary">
          <button
            v-for="tab in tabs"
            :key="tab.id"
            type="button"
            class="shrink-0 border-b-2 px-3 py-1.5 font-mono-tabular text-xs font-semibold uppercase tracking-wider transition focus-visible:outline-2 focus-visible:outline-amber-500"
            :class="
              activeTab === tab.id
                ? 'border-amber-500 text-amber-500'
                : 'border-transparent text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100'
            "
            @click="activeTab = tab.id"
          >
            {{ tab.label }}
          </button>
        </nav>
      </div>
    </header>

    <!-- Main Content -->
    <main class="mx-auto max-w-7xl px-4 py-6 sm:px-6">
      <div
        v-if="dataError"
        role="alert"
        class="border border-red-500/50 bg-red-500/10 p-4 font-mono-tabular text-xs text-red-700 dark:text-red-300"
      >
        Error loading model artifacts: {{ dataError }}
      </div>

      <div
        v-else-if="isLoadingData || !labels || !metrics"
        class="border border-zinc-300 bg-white p-8 text-center font-mono-tabular text-xs text-zinc-500 dark:border-zinc-800 dark:bg-zinc-900/70 dark:text-zinc-400"
      >
        Loading survey configuration...
      </div>

      <template v-else>
        <ClassifyView
          v-if="activeTab === 'classify'"
          :labels="labels"
          :samples="samples"
          :model-status="modelStatus"
          :selected-sample-id="selectedSampleId"
        />
        <ModelView
          v-else-if="activeTab === 'model'"
          :labels="labels"
          :metrics="metrics"
          :samples="samples"
          @select-sample="handleJumpToSample"
        />
        <FieldGuideView
          v-else-if="activeTab === 'guide'"
          :labels="labels"
          :samples="samples"
          @select-sample="handleJumpToSample"
        />
        <AboutView v-else-if="activeTab === 'about'" />
      </template>
    </main>
  </div>
</template>
