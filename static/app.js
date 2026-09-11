let selectedFile = null;
let currentSegments = [];

// DOM Elements
const dropZone = document.getElementById('dropZone');
const audioFileInput = document.getElementById('audioFileInput');
const btnDemo = document.getElementById('btnDemo');
const btnDemoInterview = document.getElementById('btnDemoInterview');
const btnProcess = document.getElementById('btnProcess');
const numSpeakersSelect = document.getElementById('numSpeakers');
const audioPreviewArea = document.getElementById('audioPreviewArea');
const audioPlayer = document.getElementById('audioPlayer');
const exportPanel = document.getElementById('exportPanel');

// Meta Stats
const metaStats = document.getElementById('metaStats');
const statDuration = document.getElementById('statDuration');
const statProcTime = document.getElementById('statProcTime');
const statSpeedup = document.getElementById('statSpeedup');

// Steps
const step1 = document.getElementById('step1');
const step2 = document.getElementById('step2');
const step3 = document.getElementById('step3');
const step4 = document.getElementById('step4');

// Tabs
const tabBtns = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');

// Protocol Elements
const protocolPlaceholder = document.getElementById('protocolPlaceholder');
const protocolBody = document.getElementById('protocolBody');
const pExecSummary = document.getElementById('pExecSummary');
const pDecisions = document.getElementById('pDecisions');
const pOpenQuestions = document.getElementById('pOpenQuestions');
const pTopics = document.getElementById('pTopics');
const tasksTableBody = document.getElementById('tasksTableBody');
const taskCountBadge = document.getElementById('taskCountBadge');
const transcriptContainer = document.getElementById('transcriptContainer');

// Chat Elements
const chatMessages = document.getElementById('chatMessages');
const chatInput = document.getElementById('chatInput');
const btnChatSend = document.getElementById('btnChatSend');

// Tab switching
tabBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    tabBtns.forEach(b => b.classList.remove('active'));
    tabContents.forEach(c => (c.style.display = 'none'));
    btn.classList.add('active');
    const target = document.getElementById(btn.dataset.tab);
    if (target) target.style.display = 'block';
  });
});

// File upload
dropZone.addEventListener('click', () => audioFileInput.click());
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files.length > 0) {
    handleFile(e.dataTransfer.files[0]);
  }
});
audioFileInput.addEventListener('change', e => {
  if (e.target.files.length > 0) {
    handleFile(e.target.files[0]);
  }
});

function handleFile(file) {
  selectedFile = file;
  audioPlayer.src = URL.createObjectURL(file);
  audioPreviewArea.style.display = 'block';
  btnProcess.disabled = false;
  btnProcess.textContent = '🚀 Хаттаманы өңдеу (' + file.name + ')';
  setStep(step1, 'done');
}

// Demo Audio 1: Sprint Review
btnDemo.addEventListener('click', () => {
  selectedFile = null;
  audioPlayer.src = '/static/demo_meeting_2min.mp3';
  audioPreviewArea.style.display = 'block';
  btnProcess.disabled = false;
  btnProcess.textContent = '🚀 Спринт-кездесуді өңдеу (2 мин)';
  setStep(step1, 'done');
  processAudio('demo_meeting_2min.mp3');
});

// Demo Audio 2: Real IT Podcast with 2 distinct speakers
if (btnDemoInterview) {
  btnDemoInterview.addEventListener('click', () => {
    selectedFile = null;
    audioPlayer.src = '/static/real_interview_speakers.mp3';
    audioPreviewArea.style.display = 'block';
    btnProcess.disabled = false;
    btnProcess.textContent = '🚀 IT-подкаст диалогын өңдеу (2 спикер)';
    setStep(step1, 'done');
    processAudio('real_interview_speakers.mp3');
  });
}

btnProcess.addEventListener('click', () => {
  processAudio(false);
});

function setStep(stepEl, state) {
  stepEl.classList.remove('active', 'done');
  if (state) stepEl.classList.add(state);
}

async function processAudio(sampleName = false) {
  btnProcess.disabled = true;
  btnDemo.disabled = true;
  if (btnDemoInterview) btnDemoInterview.disabled = true;

  setStep(step1, 'done');
  setStep(step2, 'active');
  setStep(step3, '');
  setStep(step4, '');

  const formData = new FormData();
  if (typeof sampleName === 'string') {
    formData.append('use_sample', sampleName);
  } else if (sampleName === true) {
    formData.append('use_sample', 'demo_meeting_2min.mp3');
  } else if (selectedFile) {
    formData.append('file', selectedFile);
  } else {
    formData.append('use_sample', 'demo_meeting_2min.mp3');
  }
  formData.append('num_speakers', numSpeakersSelect.value);

  try {
    const res = await fetch('/api/transcribe', {
      method: 'POST',
      body: formData
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'HTTP error ' + res.status);
    }
    const data = await res.json();

    setStep(step2, 'done');
    setStep(step3, 'done');
    setStep(step4, 'done');

    renderResults(data);
  } catch (err) {
    alert('Қате орын алды: ' + err.message);
    setStep(step2, '');
  } finally {
    btnProcess.disabled = false;
    btnDemo.disabled = false;
    if (btnDemoInterview) btnDemoInterview.disabled = false;
  }
}

function renderResults(data) {
  exportPanel.style.display = 'block';
  metaStats.style.display = 'grid';

  // Stats
  statDuration.textContent = (data.meta ? data.meta.duration : 0) + 'с';
  statProcTime.textContent = (data.meta ? data.meta.processing_time : 0) + 'с';
  statSpeedup.textContent = (data.meta ? data.meta.speedup_ratio : 1) + 'x';

  const silenceAlert = document.getElementById('silenceAlertBanner');
  const silenceAlertText = document.getElementById('silenceAlertText');
  const isSilent = (data.has_speech === false) || (!data.transcript && (!data.segments || data.segments.length === 0));

  if (isSilent) {
    if (silenceAlert) {
      silenceAlert.style.display = 'flex';
      if (silenceAlertText && data.warning) {
        silenceAlertText.textContent = data.warning;
      }
    }
    // Protocol placeholder shows informative warning state
    protocolPlaceholder.style.display = 'block';
    protocolPlaceholder.innerHTML = `
      <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🔇</div>
      <h3 style="font-size: 1.05rem; font-weight: 700; color: #FBBF24; margin-bottom: 0.4rem;">Аудиожазбада сөйлеу анықталмады</h3>
      <p style="font-size: 0.9rem; color: #D1D5DB; max-width: 500px; margin: 0 auto; line-height: 1.5;">
        ${escapeHtml(data.warning || 'Аудиожазбада анық сөз/сөйлеу анықталмады. Дыбыс тым тыныш немесе сөз жоқ.')}
      </p>
      <p style="font-size: 0.78rem; color: var(--text-muted); margin-top: 0.75rem;">
        Жүйе жалған хаттама немесе ойдан шығарылған тапсырмаларды қалыптастырмайды. Анық сөзі бар жазбаны жүктеп көріңіз.
      </p>
    `;
    protocolBody.style.display = 'none';

    renderTasks([]);
    currentSegments = [];
    renderTranscript([]);
    return;
  }

  // Normal speech detected
  if (silenceAlert) {
    silenceAlert.style.display = 'none';
  }

  // Protocol
  protocolPlaceholder.style.display = 'none';
  protocolBody.style.display = 'flex';
  pExecSummary.textContent = data.protocol.executive_summary;

  // Decisions
  pDecisions.innerHTML = '';
  if (!data.protocol.decisions || data.protocol.decisions.length === 0) {
    pDecisions.innerHTML = '<li style="color: var(--text-muted); list-style: none;">Шешімдер тіркелмеді</li>';
  } else {
    data.protocol.decisions.forEach(d => {
      const li = document.createElement('li');
      li.textContent = d;
      pDecisions.appendChild(li);
    });
  }

  // Open questions
  pOpenQuestions.innerHTML = '';
  if (!data.protocol.open_questions || data.protocol.open_questions.length === 0) {
    pOpenQuestions.innerHTML = '<li style="color: var(--text-muted); list-style: none;">Ашық сұрақтар анықталмады</li>';
  } else {
    data.protocol.open_questions.forEach(q => {
      const li = document.createElement('li');
      li.textContent = q;
      pOpenQuestions.appendChild(li);
    });
  }

  // Topics
  pTopics.innerHTML = '';
  (data.protocol.topics || []).forEach(t => {
    const div = document.createElement('div');
    div.innerHTML = '<strong>' + escapeHtml(t.topic) + ':</strong> ' + escapeHtml(t.thesis);
    pTopics.appendChild(div);
  });

  // Action Items
  renderTasks(data.protocol.action_items || []);

  // Transcript
  currentSegments = data.segments || [];
  renderTranscript(currentSegments);
}

function renderTasks(tasks) {
  tasksTableBody.innerHTML = '';
  taskCountBadge.textContent = (tasks ? tasks.length : 0) + ' тапсырма';

  if (!tasks || tasks.length === 0) {
    tasksTableBody.innerHTML = '<tr><td colspan="5" style="text-align:center; padding:1.5rem; color: var(--text-muted);">Тапсырмалар анықталмады (сөйлеу жоқ)</td></tr>';
    return;
  }

  tasks.forEach((t, idx) => {
    const tr = document.createElement('tr');
    let pClass = 'priority-medium';
    if (t.priority === 'Жоғары') pClass = 'priority-high';
    if (t.priority === 'Төмен') pClass = 'priority-low';

    tr.innerHTML = 
      '<td>' + (idx + 1) + '</td>' +
      '<td><strong>' + escapeHtml(t.assignee) + '</strong></td>' +
      '<td>' + escapeHtml(t.task) + '</td>' +
      '<td>' + escapeHtml(t.deadline) + '</td>' +
      '<td><span class="priority-badge ' + pClass + '">' + escapeHtml(t.priority) + '</span></td>';
    tasksTableBody.appendChild(tr);
  });
}

function renderTranscript(segments) {
  transcriptContainer.innerHTML = '';
  if (!segments || segments.length === 0) {
    transcriptContainer.innerHTML = '<p style="text-align:center; color: var(--text-muted); padding: 2rem;">Аудиожазбада анық сөз немесе сөйлеу фрагменттері анықталмады</p>';
    return;
  }

  segments.forEach(s => {
    const bubble = document.createElement('div');
    bubble.className = 'speaker-bubble';

    const m1 = Math.floor(s.start / 60).toString().padStart(2, '0');
    const s1 = Math.floor(s.start % 60).toString().padStart(2, '0');
    const m2 = Math.floor(s.end / 60).toString().padStart(2, '0');
    const s2 = Math.floor(s.end % 60).toString().padStart(2, '0');

    const safeSpeaker = escapeHtml(s.speaker || 'Спикер 1');
    const safeText = escapeHtml(s.text || '');

    bubble.innerHTML = 
      '<div class="speaker-header">' +
        '<span class="speaker-name-badge" title="Есімін өзгерту үшін басыңыз" onclick="renameSpeaker(\'' + safeSpeaker + '\')">👤 ' + safeSpeaker + '</span>' +
        '<span>' + m1 + ':' + s1 + ' - ' + m2 + ':' + s2 + '</span>' +
      '</div>' +
      '<p style="font-size: 0.9rem; line-height: 1.5; margin-top: 0.35rem;">' + safeText + '</p>';
    transcriptContainer.appendChild(bubble);
  });
}

window.renameSpeaker = async function(oldName) {
  const newName = prompt('«' + oldName + '» спикеріне жаңа есім енгізіңіз:', oldName);
  if (!newName || newName.trim() === '' || newName.trim() === oldName) return;

  try {
    const res = await fetch('/api/rename-speaker', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ old_name: oldName, new_name: newName.trim() })
    });
    const data = await res.json();
    if (data.success) {
      currentSegments = data.segments;
      renderTranscript(currentSegments);
      renderTasks(data.protocol.action_items);
    }
  } catch (err) {
    alert('Қате: ' + err.message);
  }
};

// RAG Chat
btnChatSend.addEventListener('click', sendChat);
chatInput.addEventListener('keypress', e => {
  if (e.key === 'Enter') sendChat();
});

async function sendChat() {
  const q = chatInput.value.trim();
  if (!q) return;

  appendChatMsg('user', q);
  chatInput.value = '';

  if (!currentSegments || currentSegments.length === 0) {
    appendChatMsg('assistant', 'Аудиожазбада сөйлеу анықталмағандықтан, сұрақтарға жауап беру мүмкін емес. Анық сөзі бар аудио жүктеңіз.');
    return;
  }

  const loadingMsg = appendChatMsg('assistant', 'Ойлануда...');

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q })
    });
    const data = await res.json();
    loadingMsg.remove();

    let text = data.answer || 'Ақпарат табылмады';
    let citeHtml = '';
    if (data.sources && data.sources.length > 0) {
      citeHtml = data.sources.map(s => 
        '<div class="chat-citation">📌 [' + escapeHtml(s.timestamp) + '] ' + escapeHtml(s.speaker) + ': &ldquo;' + escapeHtml(s.text) + '&rdquo;</div>'
      ).join('');
    }
    appendChatMsg('assistant', text, citeHtml);
  } catch (err) {
    loadingMsg.textContent = 'Қате орын алды: ' + err.message;
  }
}

function appendChatMsg(role, text, extraHtml = '') {
  const div = document.createElement('div');
  div.className = 'chat-msg ' + role;
  div.innerHTML = '<div>' + escapeHtml(text) + '</div>' + extraHtml;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return div;
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}