import { onMounted, ref } from 'vue';

export function useTheme() {
  const isDark = ref(true);

  function applyTheme(dark: boolean) {
    isDark.value = dark;
    const root = document.documentElement;
    if (dark) {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      localStorage.setItem('marslens-theme', dark ? 'dark' : 'light');
    } catch {
      // ignore storage errors
    }
  }

  function toggleTheme() {
    applyTheme(!isDark.value);
  }

  onMounted(() => {
    try {
      const saved = localStorage.getItem('marslens-theme');
      if (saved === 'light') {
        applyTheme(false);
        return;
      }
    } catch {
      // ignore
    }
    applyTheme(true);
  });

  return { isDark, toggleTheme };
}