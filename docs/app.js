'use strict';
const examples = {
  mountains: ['A mountain landscape at sunset, with two pine trees in the foreground.', 'assets/mountains.svg'],
  orbit: ['A ringed planet above a minimalist alien landscape.', 'assets/orbit.svg'],
  geometry: ['An abstract composition with a purple rectangle, peach circle and teal triangle.', 'assets/geometry.svg']
};
let request = 0;
async function choose(key) {
  const [prompt, path] = examples[key];
  const id = ++request;
  document.querySelector('#prompt').textContent = prompt;
  document.querySelector('#preview').src = path;
  document.querySelector('#download').href = path;
  document.querySelectorAll('[data-example]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.example === key)));
  const source = document.querySelector('#source');
  source.textContent = 'Loading source…';
  try {
    const response = await fetch(path);
    if (!response.ok) throw new Error('Cannot load SVG');
    const text = await response.text();
    if (id === request) source.textContent = text;
  } catch { if (id === request) source.textContent = 'Use Save SVG to inspect the source, or serve this directory over HTTP.'; }
}
document.querySelectorAll('[data-example]').forEach(b => b.addEventListener('click', () => choose(b.dataset.example)));
choose('mountains');
