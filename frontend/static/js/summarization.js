// Summary page: upload form, then the results (facts, key clauses, timeline, original text by page).
// Everything shown here comes from the document and the model's summary; nothing is inserted as HTML.
document.addEventListener('DOMContentLoaded', () => {
    setUpUpload();
    const docEl = document.getElementById('document-text');
    if (!docEl) return;

    const fullText = docEl.textContent;
    const summaryText = (document.getElementById('summary-text')?.textContent || '').trim();

    const pages = fullText.split('\f').map((p) => p.trim()).filter(Boolean);
    setUpPages(docEl, pages.length ? pages : [fullText.trim()]);
    showFacts(fullText, pages.length || 1);
    showTitle(fullText);
    showKeyClauses(summaryText, fullText);
    showTimeline(fullText);

    document.getElementById('download-btn')?.addEventListener('click', () => downloadSummary(summaryText));
    document.getElementById('share-btn')?.addEventListener('click', (e) => copySummary(summaryText, e.currentTarget));
});

const MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'];
const MONTH_RE = '(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)';
// 12 September 2025 · 12th Sep, 2025 · September 12, 2025 · 12/09/2025 · 12-09-2025 · 12.09.2025
const DATE_RES = [
    new RegExp(`\\b(\\d{1,2})(?:st|nd|rd|th)?\\s+(?:day\\s+of\\s+)?${MONTH_RE},?\\s+(\\d{4})\\b`, 'gi'),
    new RegExp(`\\b${MONTH_RE}\\s+(\\d{1,2})(?:st|nd|rd|th)?,?\\s+(\\d{4})\\b`, 'gi'),
    /\b(\d{1,2})[\/.-](\d{1,2})[\/.-](\d{4})\b/g,
];

function monthIndex(name) {
    const n = name.toLowerCase().slice(0, 3);
    return MONTHS.findIndex((m) => m.startsWith(n));
}

function findDates(text) {
    const found = [];
    const add = (d, m, y, index, raw) => {
        const date = new Date(Date.UTC(y, m, d));
        if (m < 0 || m > 11 || d < 1 || d > 31 || date.getUTCDate() !== d) return;
        found.push({ date, index, raw });
    };
    for (const match of text.matchAll(DATE_RES[0])) add(+match[1], monthIndex(match[2]), +match[3], match.index, match[0]);
    for (const match of text.matchAll(DATE_RES[1])) add(+match[2], monthIndex(match[1]), +match[3], match.index, match[0]);
    for (const match of text.matchAll(DATE_RES[2])) add(+match[1], +match[2] - 1, +match[3], match.index, match[0]);
    return found;
}

// Abbreviations whose full stop does not end a sentence (No. 004571, Rs. 2,45,000, M/s, Adv.).
const ABBREV = /\b(No|Nos|Rs|Mr|Mrs|Ms|Dr|Adv|Ltd|Pvt|Co|vs|Sr|Jr|St|Hon|Sec|Art|Cl|para|viz|i\.e|e\.g)\./gi;
const SENTENCE_END = /(?<=[.!?])\s+(?=[A-Z0-9("'])/;

function sentences(text) {
    return text.replace(/\f/g, ' ').replace(ABBREV, '$1\u2024')   // one-dot leader stands in for the abbreviation's dot
        .replace(/\b([A-Z])\.(?=\s*[A-Z])/g, '$1\u2024')         // initials, as in "Ananya K. Sharma"
        .replace(/\s*\n\s*/g, ' ').split(SENTENCE_END)
        .map((s) => s.replace(/\u2024/g, '.').replace(/\s+/g, ' ').trim()).filter(Boolean);
}

function sentenceAround(text, index) {
    // Find the sentence that contains the character at `index`.
    const marked = text.slice(0, index) + '\u0000' + text.slice(index);
    const hit = sentences(marked).find((s) => s.includes('\u0000')) || '';
    return hit.replace('\u0000', '');
}

function isShouting(s) {
    const letters = s.replace(/[^A-Za-z]/g, '');
    return letters.length > 10 && letters === letters.toUpperCase();
}

function showTimeline(text) {
    const list = document.getElementById('timeline-items');
    const byDay = new Map();
    findDates(text).forEach((d) => {
        const key = d.date.toISOString().slice(0, 10);
        if (!byDay.has(key)) byDay.set(key, d);
    });
    const events = [...byDay.values()].sort((a, b) => a.date - b.date).slice(0, 12);
    list.replaceChildren();
    if (!events.length) {
        const li = document.createElement('li');
        li.className = 'empty';
        li.textContent = 'No dates were found in this document.';
        list.appendChild(li);
        return;
    }
    events.forEach((e) => {
        const li = document.createElement('li');
        const b = document.createElement('b');
        b.textContent = formatDate(e.date);
        const span = document.createElement('span');
        let context = sentenceAround(text, e.index).replace(/^\d+\.\s+/, '').replace(/^That\s+/i, '');
        if (isShouting(context) || context.length < 12) context = 'Date given in the document';
        if (/(^|\n)\s*Dated?\s*:\s*$/i.test(text.slice(Math.max(0, e.index - 12), e.index))) context = 'Date of this document';
        if (context.length > 150) {
            // keep the part of a long sentence around the date
            const at = Math.max(0, context.indexOf(e.raw) - 60);
            context = (at > 0 ? '…' : '') + context.slice(at, at + 147).trim() + '…';
        }
        span.textContent = context.charAt(0).toUpperCase() + context.slice(1);
        span.textContent = context;
        li.append(b, span);
        list.appendChild(li);
    });
}

const KEY_TERMS = ['obligation', 'confidential', 'terminat', 'agreement', 'contract', 'liabilit', 'indemn', 'warrant', 'breach',
    'remedy', 'jurisdiction', 'notice', 'payment', 'pay ', 'cheque', 'rent', 'deposit', 'section', 'penalt', 'interest',
    'arbitration', 'dispute', 'tenant', 'landlord', 'due', 'within', 'days', 'court'];

function showKeyClauses(summaryText, fullText) {
    const list = document.getElementById('key-clauses-list');
    const pick = (text) => sentences(text)
        .map((s) => s.replace(/^(Sir|Madam|Dear Sir|Sirs),\s*/i, '').replace(/^\d+\.\s+/, '').replace(/^That\s+/i, ''))
        .map((s) => s.charAt(0).toUpperCase() + s.slice(1))
        .filter((s) => s.length > 40 && s.length < 320 && !isShouting(s) && !/^(subject|ref|to|date)\b/i.test(s)
            && KEY_TERMS.some((t) => s.toLowerCase().includes(t)));
    let clauses = pick(summaryText);
    if (clauses.length < 3) clauses = clauses.concat(pick(fullText).filter((s) => !clauses.includes(s)));
    clauses = clauses.slice(0, 8);
    list.replaceChildren();
    document.getElementById('clause-count').textContent = clauses.length ? `${clauses.length} found` : '';
    if (!clauses.length) {
        const li = document.createElement('li');
        li.className = 'empty';
        li.textContent = 'No key clauses were picked out. The summary has the main points.';
        list.appendChild(li);
        return;
    }
    clauses.forEach((c) => {
        const li = document.createElement('li');
        li.textContent = c;
        list.appendChild(li);
    });
}

function showFacts(text, pageCount) {
    const words = (text.match(/\S+/g) || []).length;
    const amounts = new Map();
    for (const m of text.matchAll(/(?:Rs\.?|INR|₹)\s?(\d[\d,]*(?:\.\d+)?)/gi)) {
        const digits = m[1].replace(/,+$/, '');
        const value = Number(digits.replace(/,/g, ''));
        if (value > 0 && !amounts.has(value)) amounts.set(value, 'Rs ' + digits);
    }
    const dates = new Set(findDates(text).map((d) => d.date.toISOString().slice(0, 10)));
    const sections = new Set((text.match(/\bSections?\s+\d+[A-Z]?/gi) || []).map((s) => s.toLowerCase()));
    const set = (id, v) => { document.getElementById(id).textContent = v; };
    set('fact-pages', pageCount);
    set('fact-words', words.toLocaleString('en-IN'));
    const shown = [...amounts.entries()].sort((a, b) => b[0] - a[0]).map(([, label]) => label);
    set('fact-amounts', shown.length ? shown.slice(0, 2).join(', ') + (shown.length > 2 ? ` and ${shown.length - 2} more` : '') : 'None');
    set('fact-dates', dates.size || 'None');
    set('fact-sections', sections.size || 'None');
    document.getElementById('doc-meta').textContent =
        `${pageCount} ${pageCount === 1 ? 'page' : 'pages'} · ${words.toLocaleString('en-IN')} words read · the file was deleted after reading`;
}

function formatDate(d) {
    return `${d.getUTCDate()} ${['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}

function showTitle(text) {
    // A heading in capitals at the top usually names the document; it may wrap over two lines.
    const lines = text.split('\n').map((l) => l.trim()).filter(Boolean);
    const first = lines.findIndex((l) => l.length > 8 && /[A-Za-z]/.test(l));
    if (first === -1) return;
    let title = lines[first];
    if (isShouting(title) && lines[first + 1] && isShouting(lines[first + 1]) && (title + lines[first + 1]).length < 120) {
        title += ' ' + lines[first + 1];
    }
    if (title.length > 120) return;
    if (isShouting(title)) {
        // Sentence case, keeping the words the document itself capitalises (names of Acts, places).
        const body = text.slice(0, 20000);
        title = title.toLowerCase().split(' ').map((w, i) => {
            const cap = w.charAt(0).toUpperCase() + w.slice(1);
            const keep = i === 0 || new RegExp(`\\b${cap.replace(/[^\w]/g, '')}\\b`).test(body.replace(/^.*$/m, ''));
            const small = /^(of|the|and|or|under|for|to|in|on|at|by|a|an|with|from)$/.test(w);
            return keep && (i === 0 || !small) && /^[a-z]/.test(w) ? cap : w;
        }).join(' ');
    }
    document.getElementById('document-title').textContent = title;
    document.title = `${title} — LawSage`;
}

function setUpPages(el, pages) {
    let current = 0;
    const cur = document.getElementById('current-page');
    const prev = document.getElementById('prev-page');
    const next = document.getElementById('next-page');
    document.getElementById('total-pages').textContent = pages.length;
    function show() {
        el.textContent = pages[current];
        el.scrollTop = 0;
        cur.textContent = current + 1;
        prev.disabled = current === 0;
        next.disabled = current === pages.length - 1;
    }
    prev.addEventListener('click', () => { if (current > 0) { current--; show(); } });
    next.addEventListener('click', () => { if (current < pages.length - 1) { current++; show(); } });
    show();
}

function setUpUpload() {
    const form = document.getElementById('upload-form');
    if (!form) return;
    const input = document.getElementById('file-input');
    const name = document.getElementById('file-name');
    const area = document.getElementById('upload-area');
    const status = document.getElementById('upload-status');
    const button = document.getElementById('upload-submit-btn');

    function showName(file) {
        if (!file) { name.hidden = true; return; }
        const size = file.size < 1048576 ? `${Math.max(1, Math.round(file.size / 1024))} KB` : `${(file.size / 1048576).toFixed(1)} MB`;
        name.textContent = `${file.name} · ${size}`;
        name.hidden = false;
    }
    input.addEventListener('change', () => showName(input.files[0]));
    ['dragenter', 'dragover'].forEach((t) => area.addEventListener(t, (e) => { e.preventDefault(); area.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((t) => area.addEventListener(t, () => area.classList.remove('over')));
    area.addEventListener('drop', (e) => {
        e.preventDefault();
        if (e.dataTransfer.files.length) {
            input.files = e.dataTransfer.files;
            showName(input.files[0]);
        }
    });
    form.addEventListener('submit', () => {
        button.disabled = true;
        button.textContent = 'Summarizing…';
        status.textContent = 'Reading and summarizing. Long documents can take a minute or more.';
    });
}

function downloadSummary(summaryText) {
    if (!summaryText) return;
    const title = document.getElementById('document-title')?.textContent || 'Legal document';
    const clauses = [...document.querySelectorAll('#key-clauses-list li:not(.empty)')].map((li) => `- ${li.textContent}`);
    const dates = [...document.querySelectorAll('#timeline-items li:not(.empty)')].map((li) => `- ${li.querySelector('b').textContent}: ${li.querySelector('span').textContent}`);
    const content = [`${title}`, '', 'Summary', summaryText, '',
        clauses.length ? 'Key clauses\n' + clauses.join('\n') + '\n' : '',
        dates.length ? 'Timeline\n' + dates.join('\n') + '\n' : '',
        'Generated by LawSage. General legal information, not legal advice.'].join('\n');
    const url = URL.createObjectURL(new Blob([content], { type: 'text/plain' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `${title.replace(/[^\w]+/g, '_').slice(0, 60)}_summary.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
}

function copySummary(summaryText, button) {
    if (!summaryText) return;
    const done = (label) => {
        const old = 'Copy summary';
        button.textContent = label;
        setTimeout(() => { button.textContent = old; }, 2000);
    };
    if (navigator.clipboard) {
        navigator.clipboard.writeText(summaryText).then(() => done('Copied'), () => done('Copy failed'));
    } else {
        done('Copy failed');
    }
}
