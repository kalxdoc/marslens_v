<script setup lang="ts">
import type { LabelsConfig, SampleItem } from '../types/marslens';

const props = defineProps<{
  labels: LabelsConfig;
  samples: SampleItem[];
}>();

const emit = defineEmits<{
  (e: 'selectSample', sampleId: string): void;
}>();

function samplesForClass(classId: number): SampleItem[] {
  return props.samples.filter((s) => s.true_id === classId).slice(0, 3);
}

function getThumbUrl(sample: SampleItem) {
  return `/samples/${sample.filename}`;
}
</script>

<template>
  <div class="space-y-4">
    <div class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70">
      <h2 class="font-mono-tabular text-xs font-semibold uppercase tracking-wider text-zinc-500">
        HiRISE Surface Landmark Field Guide
      </h2>
      <p class="mt-1 text-xs text-zinc-600 dark:text-zinc-400">
        Reference examples from the held-out test set for each cataloged Martian geological class. Click any tile to inspect it in the classifier.
      </p>
    </div>

    <div class="grid grid-cols-1 gap-4 md:grid-cols-2">
      <article
        v-for="cls in labels.classes"
        :key="cls.id"
        class="border border-zinc-300 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900/70"
      >
        <div class="flex items-baseline justify-between">
          <h3 class="text-base font-bold capitalize">{{ cls.name }}</h3>
          <span class="font-mono-tabular text-xs text-zinc-500">Class ID {{ cls.id }}</span>
        </div>
        <p class="mt-1 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
          {{ cls.description }}
        </p>

        <div class="mt-3 grid grid-cols-3 gap-2">
          <button
            v-for="sample in samplesForClass(cls.id)"
            :key="sample.id"
            type="button"
            class="group overflow-hidden border border-zinc-300 text-left transition hover:border-amber-500 focus-visible:outline-2 focus-visible:outline-amber-500 dark:border-zinc-700"
            @click="emit('selectSample', sample.id)"
          >
            <img
              :src="getThumbUrl(sample)"
              :alt="`${cls.name} example`"
              class="aspect-square w-full object-cover grayscale"
              loading="lazy"
            />
            <span class="block truncate bg-zinc-100 px-1.5 py-0.5 font-mono-tabular text-[10px] text-zinc-600 group-hover:text-amber-500 dark:bg-zinc-950 dark:text-zinc-400">
              Test in Classify →
            </span>
          </button>
        </div>
      </article>
    </div>
  </div>
</template>