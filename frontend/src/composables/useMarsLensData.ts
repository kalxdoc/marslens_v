import { ref } from 'vue';
import type { LabelsConfig, MetricsReport, SampleItem } from '../types/marslens';

export function useMarsLensData() {
  const labels = ref<LabelsConfig | null>(null);
  const metrics = ref<MetricsReport | null>(null);
  const samples = ref<SampleItem[]>([]);
  const dataError = ref<string | null>(null);
  const isLoadingData = ref(false);

  async function loadAllData() {
    isLoadingData.value = true;
    dataError.value = null;

    try {
      const [labelsRes, metricsRes, samplesRes] = await Promise.all([
        fetch('/model/labels.json'),
        fetch('/model/metrics.json'),
        fetch('/samples/samples.json'),
      ]);

      if (!labelsRes.ok) {
        throw new Error(`Failed to load /model/labels.json (HTTP ${labelsRes.status})`);
      }
      if (!metricsRes.ok) {
        throw new Error(`Failed to load /model/metrics.json (HTTP ${metricsRes.status})`);
      }
      if (!samplesRes.ok) {
        throw new Error(`Failed to load /samples/samples.json (HTTP ${samplesRes.status})`);
      }

      labels.value = (await labelsRes.json()) as LabelsConfig;
      metrics.value = (await metricsRes.json()) as MetricsReport;

      const raw = await samplesRes.json();
      const list: SampleItem[] = Array.isArray(raw) ? raw : raw.samples ?? [];
      samples.value = list.map((item, idx) => ({
        ...item,
        id: item.id ?? `sample-${idx}-${item.filename}`,
      }));
    } catch (err) {
      dataError.value = err instanceof Error ? err.message : 'Failed to load model artifacts.';
    } finally {
      isLoadingData.value = false;
    }
  }

  return {
    labels,
    metrics,
    samples,
    dataError,
    isLoadingData,
    loadAllData,
  };
}
