<script setup lang="ts">
import { computed, ref } from 'vue';
import type { LabelsConfig, MetricsReport, SampleItem } from '../types/marslens';

const props = defineProps<{
  labels: LabelsConfig;
  metrics: MetricsReport;
  samples: SampleItem[];
}>();

const emit = defineEmits<{
  (e: 'selectSample', sampleId: string): void;
}>();

const selectedTrueRow = ref<number | null>(null);

const classOrder = computed(() => props.labels.classes.map((c) => c.name));

const weakestClasses = computed(() => {
  return Object.entries(props.metrics.per_class)
    .map(([name, m]) => ({ name, f1: m.f1, recall: m.recall }))
    .sort((a, b) => a.f1 - b.f1)
    .slice(0, 2);
});

const maxMatrixCell = computed(() => {
  let maxVal = 1;
  for (const row of props.metrics.confusion_matrix) {
    for (const v of row) {
      if (v > maxVal) maxVal = v;
    }
  }
  return maxVal;
});

const filteredSamples = computed(() => {
  if (selectedTrueRow.value === null) return [];
  return props.samples.filter((s) => s.true_id === selectedTrueRow.value);
});

function getThumbUrl(sample: SampleItem) {
  return `/samples/${sample.filename}`;
}
</script>

<template>
  <div class="space-y-6">
    <!-- Headline Metric Cards -->
    <div class="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
      <div class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70">
        <div class="font-mono-tabular text-[11px] uppercase tracking-wider text-zinc-500">Macro-F1 (Primary)</div>
        <div class="mt-1 font-mono-tabular text-3xl font-bold text-amber-500">
          {{ (metrics.macro_f1 * 100).toFixed(2) }}%
        </div>
        <div class="mt-1 text-xs text-zinc-500">Unweighted mean across {{ classOrder.length }} classes</div>
      </div>

      <div class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70">
        <div class="font-mono-tabular text-[11px] uppercase tracking-wider text-zinc-500">Overall Accuracy</div>
        <div class="mt-1 font-mono-tabular text-3xl font-bold">
          {{ (metrics.accuracy * 100).toFixed(2) }}%
        </div>
        <div class="mt-1 text-xs text-zinc-500">Evaluated on {{ metrics.n_test.toLocaleString() }} test crops</div>
      </div>

      <div class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70">
        <div class="font-mono-tabular text-[11px] uppercase tracking-wider text-zinc-500">Architecture</div>
        <div class="mt-1 font-mono-tabular text-lg font-semibold">MobileNetV2 + 6-Layer</div>
        <div class="mt-1 text-xs text-zinc-500">256-128-128-64-32-16 dense head</div>
      </div>

      <div class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70">
        <div class="font-mono-tabular text-[11px] uppercase tracking-wider text-zinc-500">Dataset & Date</div>
        <div class="mt-1 font-mono-tabular text-sm font-semibold">{{ metrics.dataset_version }}</div>
        <div class="mt-1 font-mono-tabular text-xs text-zinc-500">{{ metrics.trained_on }}</div>
      </div>
    </div>

    <!-- Per-Class Table & Interactive Confusion Matrix -->
    <div class="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <section class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70 lg:col-span-5">
        <h2 class="mb-3 font-mono-tabular text-xs font-semibold uppercase tracking-wider text-zinc-500">
          Per-Class Test Metrics
        </h2>
        <div class="overflow-x-auto">
          <table class="w-full border-collapse font-mono-tabular text-xs">
            <thead>
              <tr class="border-b border-zinc-300 text-left text-[11px] text-zinc-500 dark:border-zinc-800">
                <th class="py-2 pr-2">Class</th>
                <th class="py-2 px-2 text-right">Prec</th>
                <th class="py-2 px-2 text-right">Rec</th>
                <th class="py-2 px-2 text-right">F1</th>
                <th class="py-2 pl-2 text-right">Supp</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="cname in classOrder"
                :key="cname"
                class="border-b border-zinc-200/70 dark:border-zinc-800/70"
              >
                <td class="py-2 pr-2 font-medium capitalize">{{ cname }}</td>
                <td class="py-2 px-2 text-right">
                  {{ ((metrics.per_class[cname]?.precision ?? 0) * 100).toFixed(1) }}%
                </td>
                <td class="py-2 px-2 text-right">
                  {{ ((metrics.per_class[cname]?.recall ?? 0) * 100).toFixed(1) }}%
                </td>
                <td class="py-2 px-2 text-right font-semibold text-amber-500">
                  {{ ((metrics.per_class[cname]?.f1 ?? 0) * 100).toFixed(1) }}%
                </td>
                <td class="py-2 pl-2 text-right text-zinc-500">
                  {{ (metrics.per_class[cname]?.support ?? 0).toLocaleString() }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70 lg:col-span-7">
        <div class="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 class="font-mono-tabular text-xs font-semibold uppercase tracking-wider text-zinc-500">
            Confusion Matrix (Click any row to inspect samples)
          </h2>
          <span class="font-mono-tabular text-[11px] text-zinc-500">Rows: True · Cols: Predicted</span>
        </div>

        <div class="overflow-x-auto">
          <table class="w-full border-collapse font-mono-tabular text-[11px]">
            <thead>
              <tr>
                <th class="p-1.5 text-left text-zinc-500">True \ Pred</th>
                <th
                  v-for="cname in classOrder"
                  :key="cname"
                  class="p-1.5 text-center capitalize text-zinc-500"
                >
                  {{ cname.slice(0, 6) }}
                </th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="(row, rIdx) in metrics.confusion_matrix"
                :key="rIdx"
                class="cursor-pointer border-t border-zinc-200 transition hover:bg-amber-500/10 dark:border-zinc-800"
                :class="selectedTrueRow === rIdx ? 'ring-1 ring-amber-500' : ''"
                @click="selectedTrueRow = selectedTrueRow === rIdx ? null : rIdx"
              >
                <td class="p-1.5 font-medium capitalize">{{ classOrder[rIdx] }}</td>
                <td
                  v-for="(val, cIdx) in row"
                  :key="cIdx"
                  class="p-1.5 text-center"
                  :title="`True: ${classOrder[rIdx]} | Pred: ${classOrder[cIdx]} | Count: ${val}`"
                  :style="{
                    backgroundColor:
                      val > 0
                        ? `rgba(245, 158, 11, ${Math.max(0.08, Math.sqrt(val / maxMatrixCell) * 0.75)})`
                        : 'transparent',
                  }"
                >
                  {{ val }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- Sample Drawer for Clicked Confusion Matrix Row -->
        <div
          v-if="selectedTrueRow !== null"
          class="mt-4 border-t border-zinc-200 pt-3 dark:border-zinc-800"
        >
          <div class="mb-2 flex items-center justify-between font-mono-tabular text-xs">
            <span class="capitalize">
              Sample tiles with true class: <strong class="text-amber-500">{{ classOrder[selectedTrueRow] }}</strong>
            </span>
            <button
              type="button"
              class="text-zinc-500 hover:text-amber-500"
              @click="selectedTrueRow = null"
            >
              Clear
            </button>
          </div>
          <div class="flex flex-wrap gap-2">
            <button
              v-for="s in filteredSamples"
              :key="s.id"
              type="button"
              class="group border border-zinc-300 p-1 hover:border-amber-500 dark:border-zinc-700"
              @click="emit('selectSample', s.id)"
            >
              <img :src="getThumbUrl(s)" :alt="s.true_label" class="h-14 w-14 object-cover grayscale" />
              <span class="mt-0.5 block font-mono-tabular text-[10px] text-zinc-500 group-hover:text-amber-500">
                Classify →
              </span>
            </button>
          </div>
        </div>
      </section>
    </div>

    <!-- Model Card -->
    <section class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70">
      <h2 class="mb-3 font-mono-tabular text-xs font-semibold uppercase tracking-wider text-zinc-500">
        Model Card & Engineering Notes
      </h2>
      <div class="grid grid-cols-1 gap-4 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400 md:grid-cols-3">
        <div>
          <h3 class="font-semibold text-zinc-900 dark:text-zinc-100">Data & Leakage Control</h3>
          <p class="mt-1">
            Trained on NASA/JPL HiRISE v3.2 (64,947 crops across 232 orbital observations). Uses the official
            <code>labels-map-proj-v3_2_train_val_test.txt</code> split so rotated/flipped siblings never leak across train and test sets.
          </p>
        </div>
        <div>
          <h3 class="font-semibold text-zinc-900 dark:text-zinc-100">Imbalance & Weakest Classes</h3>
          <p class="mt-1">
            Because the <code>other</code> class dominates the archive, training uses inverse-frequency class weights and evaluation prioritizes Macro-F1.
            Lowest F1 classes in this run:
            <strong class="text-zinc-900 dark:text-zinc-100">
              {{ weakestClasses.map((w) => `${w.name} (${(w.f1 * 100).toFixed(1)}%)`).join(', ') || 'N/A' }}
            </strong>.
          </p>
        </div>
        <div>
          <h3 class="font-semibold text-zinc-900 dark:text-zinc-100">Intended Use & Limitations</h3>
          <p class="mt-1">
            Built for academic demonstration and orbital archive triage exploration. Trained exclusively on grayscale map-projected HiRISE crops; not calibrated for rover Mastcam imagery or operational planetary science decisions.
          </p>
        </div>
      </div>
    </section>
  </div>
</template>