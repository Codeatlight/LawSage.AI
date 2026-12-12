document.addEventListener('DOMContentLoaded', () => {
    const sendButton = document.getElementById('send-button');
    const userInput = document.getElementById('user-input');

    sendButton.addEventListener('click', sendMessage);
    userInput.addEventListener('keypress', (event) => {
        if (event.key === 'Enter') {
            sendMessage();
        }
    });

    function sendMessage() {
        const message = userInput.value.trim();
        if (message === '') return;
        addMessage(message, 'user');

        fetch('/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/x-www-form-urlencoded',
            },
            body: new URLSearchParams({ 
                prompt: message 
            })
        })
        .then(response => response.json().then(data => ({ ok: response.ok, data })))
        .then(({ ok, data }) => {
            if (!ok) throw new Error(data.error || 'Sorry, there was an error processing your request.');
            addMessage(data.response, 'ai');
        })
        .catch(error => {
            console.error('Error:', error);
            addMessage(error.message || 'Sorry, there was an error processing your request.', 'ai');
        })
        .finally(() => {
            userInput.value = '';
        });
    }

    function addMessage(text, type) {
        const messageContainer = document.querySelector('.chat-messages');
        const messageElement = document.createElement('div');
        messageElement.classList.add('message');
        messageElement.classList.add(type === 'user' ? 'user-message' : 'ai-message');
        messageElement.textContent = text;
        messageContainer.appendChild(messageElement);
        messageContainer.scrollTop = messageContainer.scrollHeight;
    }

    // Past questions in the sidebar: clicking one shows that question and its answer.
    const chatList = document.querySelector('.chat-list');
    function showPastChat(item) {
        if (!item || !item.dataset.query) return;
        const messageContainer = document.querySelector('.chat-messages');
        messageContainer.replaceChildren();
        addMessage(item.dataset.query, 'user');
        addMessage(item.dataset.response, 'ai');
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
});