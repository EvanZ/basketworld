// Rasterize the displayed SVG with its computed styles; no chart data is resampled.
export async function downloadChartPng(svg, { title, subtitle = '', footer = '', annotations = [], legend = [], filename = 'chart' } = {}) {
  if (!svg) throw new Error('No graph is available to download.');
  const rect = svg.getBoundingClientRect();
  if (!rect.width || !rect.height) throw new Error('The graph is not visible.');
  const clone = svg.cloneNode(true);
  const originalNodes = [svg, ...svg.querySelectorAll('*')];
  const clonedNodes = [clone, ...clone.querySelectorAll('*')];
  const properties = ['color', 'fill', 'fill-opacity', 'stroke', 'stroke-width', 'stroke-opacity', 'stroke-dasharray', 'opacity', 'font-family', 'font-size', 'font-weight', 'text-anchor', 'dominant-baseline', 'vector-effect'];
  originalNodes.forEach((node, i) => {
    const style = getComputedStyle(node);
    for (const name of properties) {
      const value = style.getPropertyValue(name);
      if (value) clonedNodes[i].style.setProperty(name, value);
    }
  });
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('width', rect.width);
  clone.setAttribute('height', rect.height);
  clone.style.overflow = 'visible';
  const blob = new Blob([new XMLSerializer().serializeToString(clone)], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    await new Promise((resolve, reject) => { image.onload = resolve; image.onerror = () => reject(new Error('Could not render the graph.')); image.src = url; });
    const width = Math.max(1200, Math.ceil(rect.width * 2)), scale = (width - 120) / rect.width;
    const chartHeight = rect.height * scale, top = 126, bottom = footer ? 92 : 55;
    const canvas = document.createElement('canvas'); canvas.width = width; canvas.height = Math.ceil(top + chartHeight + bottom);
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#091426'; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#f2f7ff'; ctx.font = 'bold 29px sans-serif'; ctx.fillText(title || 'Training graph', 50, 44, width - 100);
    ctx.font = '19px sans-serif'; ctx.fillStyle = '#a9bbd3'; ctx.fillText(subtitle, 50, 76, width - 100);
    let legendX = 50;
    for (const item of legend) {
      ctx.fillStyle = item.color; ctx.fillRect(legendX, 95, 16, 8);
      ctx.fillStyle = '#cbd9ea'; ctx.font = '16px sans-serif'; ctx.fillText(item.label, legendX + 22, 105);
      legendX += ctx.measureText(item.label).width + 55;
    }
    ctx.drawImage(image, 60, top, rect.width * scale, chartHeight);
    ctx.font = 'bold 16px sans-serif'; ctx.textAlign = 'center'; ctx.fillStyle = '#ffe79a';
    for (const label of annotations) {
      const x = 60 + label.x * scale, y = top + label.y * scale + (label.below ? 23 : -12);
      ctx.fillText(label.text, x, Math.max(top - 4, Math.min(top + chartHeight + 20, y)));
    }
    ctx.textAlign = 'left'; ctx.font = '18px sans-serif'; ctx.fillStyle = '#a9bbd3';
    if (footer) ctx.fillText(footer, 50, top + chartHeight + 53, width - 100);
    const png = await new Promise((resolve, reject) => canvas.toBlob(value => value ? resolve(value) : reject(new Error('PNG encoding failed.')), 'image/png'));
    const pngUrl = URL.createObjectURL(png);
    const link = document.createElement('a'); link.href = pngUrl; link.download = `${String(filename).replace(/[^a-z0-9._-]+/gi, '-').replace(/^-+|-+$/g, '') || 'chart'}.png`;
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(pngUrl), 1000);
  } finally { URL.revokeObjectURL(url); }
}
