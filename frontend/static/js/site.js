// Live question box: count characters, refill from the examples.
const q = document.getElementById('q');
const count = document.getElementById('q-count');
if (q && count) {
  const update = () => { count.textContent = q.value.length; };
  q.addEventListener('input', update);
  document.querySelectorAll('.example').forEach((b) => b.addEventListener('click', () => {
    q.value = b.textContent.trim(); update(); q.focus();
  }));
  update();
}

// Entrances: each part of a section rises once, staggered. Content is visible without script.
const parts = document.querySelectorAll('.section-title, .ask-form > *, .stage, .statement, .evidence-fig, .faq-title, .faq-fig, details, .choose-row, .foot-invite, .foot-links li');
if ('IntersectionObserver' in window && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
  parts.forEach((el) => el.classList.add('rise'));
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      const siblings = [...e.target.parentElement.children].filter((c) => c.classList.contains('rise'));
      e.target.style.transitionDelay = `${Math.max(0, siblings.indexOf(e.target)) * 75}ms`;
      e.target.classList.add('in');
      io.unobserve(e.target);
    });
  }, { threshold: 0.15 });
  parts.forEach((el) => io.observe(el));
  const band = document.querySelector('.band');
  if (band) new IntersectionObserver(([e], o) => { if (e.isIntersecting) { band.classList.add('in'); o.disconnect(); } }, { threshold: 0.2 }).observe(band);
}
