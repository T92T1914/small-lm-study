/* Set the appearance before the page paints. The page reads the same without scripts, in Obscur. */
(function () {
  'use strict';
  const key = 'small-lm-study.appearance.v1';
  const choices = ['auto', 'clair', 'obscur'];
  const root = document.documentElement;
  let choice = 'obscur';
  try {
    const saved = localStorage.getItem(key);
    if (choices.includes(saved)) choice = saved;
  } catch (_) { /* Without storage the page keeps Obscur. */ }
  root.dataset.appearance = choice;
  document.addEventListener('DOMContentLoaded', () => {
    const control = document.getElementById('appearance');
    if (!control) return;
    control.value = choice;
    control.disabled = false;
    control.addEventListener('change', () => {
      choice = choices.includes(control.value) ? control.value : 'obscur';
      root.dataset.appearance = choice;
      try { localStorage.setItem(key, choice); }
      catch (_) { /* The choice still holds until the page is closed. */ }
    });
  });
})();
