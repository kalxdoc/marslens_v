<template>
  <div class="mx-auto max-w-3xl space-y-6">
    <section class="border border-zinc-300 bg-white p-6 dark:border-zinc-800 dark:bg-zinc-900/70">
      <h2 class="font-mono-tabular text-xs font-semibold uppercase tracking-wider text-amber-500">
        About MarsLens
      </h2>
      <p class="mt-2 text-sm leading-relaxed text-zinc-700 dark:text-zinc-300">
        MarsLens is a static, zero-backend deep-learning web application that classifies Martian surface landforms from NASA/JPL High Resolution Imaging Science Experiment (HiRISE) orbital imagery directly inside your browser using ONNX Runtime Web.
      </p>

      <div class="mt-5 border-l-2 border-amber-500 bg-zinc-50 p-3.5 text-xs leading-relaxed text-zinc-700 dark:bg-zinc-950 dark:text-zinc-300">
        <strong>Client-Side Privacy Guarantee:</strong> All image preprocessing, neural network inference, and 49-patch occlusion sensitivity runs execute locally in your browser's WebAssembly sandbox. Uploaded images are never transmitted to or stored on any external server.
      </div>
    </section>

    <section class="border border-zinc-300 bg-white p-6 dark:border-zinc-800 dark:bg-zinc-900/70">
      <h2 class="font-mono-tabular text-xs font-semibold uppercase tracking-wider text-zinc-500">
        Dataset & Academic Citations
      </h2>
      <ul class="mt-3 space-y-3 text-xs leading-relaxed text-zinc-700 dark:text-zinc-300">
        <li class="border-b border-zinc-200 pb-3 dark:border-zinc-800">
          <strong>Dataset:</strong> Doran, G., Lu, S., Mandrake, L., &amp; Wagstaff, K. (2020).
          <em>Mars orbital image (HiRISE) labeled data set version 3.2</em> [Data set]. Zenodo / NASA PDS Imaging Atlas.
          <br />
          <a
            href="https://doi.org/10.5281/zenodo.4002935"
            target="_blank"
            rel="noopener noreferrer"
            class="font-mono-tabular text-amber-500 underline hover:text-amber-400"
          >
            DOI: 10.5281/zenodo.4002935
          </a>
        </li>
        <li>
          <strong>Reference Paper:</strong> Wagstaff, K. L., Lu, Y., Stanboli, A., Grimes, K., Gowda, T., &amp; Padams, J. (2018).
          <em>Deep Mars: CNN Classification of Mars Imagery for the PDS Imaging Atlas</em>. Proceedings of the AAAI Conference on Artificial Intelligence, 32(1).
        </li>
      </ul>
    </section>
  </div>
</template>