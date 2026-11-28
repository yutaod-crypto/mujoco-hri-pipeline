// Small review videos should remain seekable on basic local HTTP servers that
// lack byte-range support. Dataset archives are never fetched by this helper.
for (const video of document.querySelectorAll('video[data-seekable-preview]')) {
  if (location.protocol === 'file:') continue;
  const source = video.querySelector('source')?.src || video.src;
  video.dataset.previewStatus = 'loading';
  fetch(source, {headers: {Range: 'bytes=0-0'}}).then(async response => {
    if (!response.ok) throw new Error(`Video HTTP ${response.status}`);
    if (response.status === 206) {
      await response.body?.cancel();
      video.dataset.previewStatus = 'range-supported';
      return;
    }
    const url = URL.createObjectURL(await response.blob());
    video.addEventListener('loadedmetadata', () => {
      video.dataset.previewStatus = 'seekable';
    }, {once: true});
    video.src = url;
    video.load();
    window.addEventListener('pagehide', () => URL.revokeObjectURL(url), {once: true});
  }).catch(error => {
    video.dataset.previewStatus = 'native-fallback';
    console.warn('Review video uses native loading:', error.message);
  });
}
