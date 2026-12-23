// Legal chat: send questions, show answers, reopen past questions from the list.
document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('chat-form');
    const userInput = document.getElementById('user-input');
    const sendButton = document.getElementById('send-button');
    const count = document.getElementById('ask-count');
    const thread = document.querySelector('.chat-messages');
    const chatList = document.querySelector('.chat-list');
    let busy = false;

    function updateCount() {
        count.textContent = userInput.value.length;
        sendButton.disabled = busy || userInput.value.trim() === '';
    }

    function addMessage(text, type) {
        const message = document.createElement('div');
        message.className = 'message ' + (type === 'user' ? 'user-message' : 'ai-message');
        if (type !== 'user') {
            const who = document.createElement('span');
            who.className = 'who';
            who.textContent = 'LawSage';
            message.appendChild(who);
        }
        // textContent, not innerHTML: answers are model output and must not run as HTML.
        String(text).split(/\n{2,}/).forEach((part) => {
            const p = document.createElement('p');
            p.textContent = part.trim();
            message.appendChild(p);
        });
        thread.appendChild(message);
        message.scrollIntoView({ block: 'end', behavior: 'smooth' });
        return message;
    }

    // Under an answer: the sections it cites, what could not be checked against the law it was
    // given, and (folded) every section it was given. `checks` is null for an answer saved by an
    // earlier version, which kept only the text.
    function addChecks(message, checks) {
        const line = (text, look) => {
            const p = document.createElement('p');
            p.className = look;
            p.textContent = text;
            message.appendChild(p);
        };
        if (!checks) {
            line('Saved by an earlier version of LawSage, without its sections and warnings. Ask the question again to see them.', 'cite-warn');
            return;
        }
        const sources = checks.sources || [];
        const unchecked = checks.unchecked || [];
        const cited = sources.filter((s) => s.cited);
        if (cited.length) {
            const based = document.createElement('div');
            based.className = 'based-on';
            const head = document.createElement('p');
            head.textContent = 'Based on the text of:';
            const list = document.createElement('ul');
            cited.forEach((s) => {
                const li = document.createElement('li');
                li.textContent = s.label;
                list.appendChild(li);
            });
            based.append(head, list);
            message.appendChild(based);
        }
        if (!sources.length) {
            line('LawSage found no law text for this question, so this answer is not checked against the law. Verify it before relying on it.', 'cite-warn');
        } else if (!cited.length) {
            line('This answer names none of the sections LawSage looked up, so it is not checked against the law. Verify it before relying on it.', 'cite-warn');
        }
        if (unchecked.length) {
            line(`Not checked against the law text: ${unchecked.join(', ')}. Verify before relying on it.`, 'cite-warn');
        }
        if (checks.search_helped === false) {
            line('The step that turns everyday words into legal terms was not available, so the search may have missed the right section. If the answer does not fit, ask again later.', 'cite-warn');
        }
        if (sources.length) {
            const box = document.createElement('details');
            box.className = 'sources';
            const summary = document.createElement('summary');
            summary.textContent = `All ${sources.length} sections LawSage looked up`;
            const list = document.createElement('ul');
            sources.forEach((s) => {
                const li = document.createElement('li');
                li.textContent = s.label;
                list.appendChild(li);
            });
            box.append(summary, list);
            message.appendChild(box);
        }
        message.scrollIntoView({ block: 'end', behavior: 'smooth' });
    }

    function clearThread() {
        thread.querySelectorAll('.message:not(.welcome)').forEach((m) => m.remove());
        const welcome = thread.querySelector('.welcome');
        if (welcome) welcome.hidden = true;
    }

    function sendMessage() {
        const message = userInput.value.trim();
        if (!message || busy) return;
        const welcome = thread.querySelector('.welcome');
        if (welcome) welcome.hidden = true;
        addMessage(message, 'user');
        const pending = addMessage('Thinking…', 'ai');
        pending.classList.add('pending');
        busy = true;
        userInput.value = '';
        updateCount();

        fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
            body: new URLSearchParams({ prompt: message })
        })
            .then((response) => response.json().then((data) => ({ ok: response.ok, data })))
            .then(({ ok, data }) => {
                if (!ok) throw new Error(data.error || 'Sorry, there was an error processing your request.');
                pending.remove();
                addChecks(addMessage(data.response, 'ai'), data);
                if (data.model) document.getElementById('model-name').textContent = data.model;
                addToList(message, data);
            })
            .catch((error) => {
                pending.remove();
                addMessage(error.message || 'Sorry, there was an error processing your request.', 'ai').classList.add('error');
            })
            .finally(() => {
                busy = false;
                updateCount();
                userInput.focus();
            });
    }

    // The question just answered goes to the top of the saved list.
    function addToList(query, answer) {
        if (!chatList) return;
        chatList.querySelector('.empty')?.remove();
        const li = document.createElement('li');
        li.className = 'row chat-item';
        li.tabIndex = 0;
        li.setAttribute('role', 'button');
        li.title = query;
        li.dataset.query = query;
        li.dataset.response = answer.response;
        li.dataset.checks = JSON.stringify({ sources: answer.sources, unchecked: answer.unchecked, search_helped: answer.search_helped });
        const b = document.createElement('b'); b.textContent = query;
        const t = document.createElement('time'); t.textContent = 'Now';
        const p = document.createElement('p'); p.textContent = answer.response.slice(0, 90);
        li.append(b, t, p);
        chatList.querySelectorAll('.chat-item').forEach((i) => i.removeAttribute('aria-current'));
        li.setAttribute('aria-current', 'true');
        chatList.prepend(li);
        const head = document.querySelector('#list-title span');
        if (head) head.textContent = `${chatList.querySelectorAll('.chat-item').length} saved`;
    }

    form.addEventListener('submit', (event) => { event.preventDefault(); sendMessage(); });
    userInput.addEventListener('input', updateCount);
    userInput.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            sendMessage();
        }
    });

    // Example questions fill the box.
    document.querySelectorAll('.starter').forEach((b) => b.addEventListener('click', () => {
        userInput.value = b.textContent.trim();
        updateCount();
        userInput.focus();
    }));

    // A question passed from the home page (?q=...) is placed in the box, ready to send.
    const fromHome = new URLSearchParams(window.location.search).get('q');
    if (fromHome) {
        userInput.value = fromHome.slice(0, 500);
        history.replaceState(null, '', window.location.pathname);
    }

    function savedChecks(item) {
        try {
            return JSON.parse(item.dataset.checks || 'null');
        } catch {
            return null;
        }
    }

    // Past questions: clicking one shows that question, its answer and what was checked.
    function showPastChat(item) {
        if (!item || !item.dataset.query) return;
        clearThread();
        chatList.querySelectorAll('.chat-item').forEach((i) => i.removeAttribute('aria-current'));
        item.setAttribute('aria-current', 'true');
        addMessage(item.dataset.query, 'user');
        addChecks(addMessage(item.dataset.response, 'ai'), savedChecks(item));
    }
    if (chatList) {
        chatList.addEventListener('click', (event) => showPastChat(event.target.closest('.chat-item')));
        chatList.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                showPastChat(event.target.closest('.chat-item'));
            }
        });
    }

    document.getElementById('new-question').addEventListener('click', () => {
        clearThread();
        const welcome = thread.querySelector('.welcome');
        if (welcome) welcome.hidden = false;
        chatList.querySelectorAll('.chat-item').forEach((i) => i.removeAttribute('aria-current'));
        userInput.focus();
    });

    // Show which model is answering.
    fetch('/api/chat/model-info')
        .then((r) => (r.ok ? r.json() : null))
        .then((info) => {
            if (info && info.model_name) document.getElementById('model-name').textContent = info.model_name.split('/').pop();
        })
        .catch(() => {});

    updateCount();
});
