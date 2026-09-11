let selectedFile = null;
let currentSegments = [];
let currentProtocol = null;

// DOM Elements
const dropZone = document.getElementById('dropZone');
const audioFileInput = document.getElementById('audioFileInput');
const btnDemo = document.getElementById('btnDemo');
const btnDemoInterview = document.getElementById('btnDemoInterview');
const btnProcess = document.getElementById('btnProcess');
const btnProcessIcon = document.getElementById('btnProcessIcon');
const btnProcessText = document.getElementById('btnProcessText');
const numSpeakersSelect = document.getElementById('numSpeakers');
const audioPreviewArea = document.getElementById('audioPreviewArea');
const audioPlayer = document.getElementById('audioPlayer');
const currentAudioName = document.getElementById('currentAudioName');
const exportPanel = document.getElementById('exportPanel');
const projectSelect = document.getElementById('projectSelect');

// Telemetry
const metaStats = document.getElementById('metaStats');
const statDuration = document.getElementById('statDuration');
const statProcTime = document.getElementById('statProcTime');
const statSpeedup = document.getElementById('statSpeedup');
const statLang = document.getElementById('statLang');
const cudaChipText = document.getElementById('cudaChipText');
const silenceAlertBanner = document.getElementById('silenceAlertBanner');
const silenceAlertText = document.getElementById('silenceAlertText');

// Pipeline Steps
const step1 = document.getElementById('step1');
const step2 = document.getElementById('step2');
const step3 = document.getElementById('step3');
const step4 = document.getElementById('step4');

// Tabs
const tabBtns = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');
const tabTaskCountPill = document.getElementById('tabTaskCountPill');

// Protocol Elements
const protocolPlaceholder = document.getElementById('protocolPlaceholder');
const protocolBody = document.getElementById('protocolBody');
const pExecSummary = document.getElementById('pExecSummary');
const btnCopySummary = document.getElementById('btnCopySummary');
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

// 1. Initial Status Check
async function checkSystemStatus() {
  try {
    const res = await fetch('/api/status');
    if (res.ok) {
      const data = await res.json();
      if (data.cuda_available && cudaChipText) {
        cudaChipText.textContent = `CUDA (Active • ${data.compute_type || 'int8_float16'})`;
      }
    }
  } catch (e) {
    console.warn('Status check failed:', e);
  }
}
checkSystemStatus();

// 2. Tab Navigation
tabBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    tabBtns.forEach(b => b.classList.remove('active'));
    tabContents.forEach(c => {
      c.style.display = 'none';
      c.classList.remove('active-tab');
    });
    btn.classList.add('active');
    const target = document.getElementById(btn.dataset.tab);
    if (target) {
      target.style.display = 'block';
      target.classList.add('active-tab');
    }
  });
});

// 3. File Upload & Drag-and-Drop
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
  currentAudioName.textContent = file.name;
  audioPreviewArea.style.display = 'block';
  btnProcess.disabled = false;
  btnProcessText.textContent = 'Хаттаманы өңдеу (' + file.name + ')';
  setStep(step1, 'done');
}

// 4. Quick Demo Handlers
btnDemo.addEventListener('click', () => {
  selectedFile = null;
  audioPlayer.src = '/static/demo_meeting_2min.mp3';
  currentAudioName.textContent = 'demo_meeting_2min.mp3 (Спринт-жиналыс)';
  audioPreviewArea.style.display = 'block';
  btnProcess.disabled = false;
  btnProcessText.textContent = 'Спринт-жиналысты өңдеу (2 мин)';
  setStep(step1, 'done');
  processAudio('demo_meeting_2min.mp3');
});

if (btnDemoInterview) {
  btnDemoInterview.addEventListener('click', () => {
    selectedFile = null;
    audioPlayer.src = '/static/real_interview_speakers.mp3';
    currentAudioName.textContent = 'real_interview_speakers.mp3 (IT-подкаст / Монолог)';
    audioPreviewArea.style.display = 'block';
    btnProcess.disabled = false;
    btnProcessText.textContent = 'Сұхбат/монологты өңдеу (1.5 мин)';
    setStep(step1, 'done');
    processAudio('real_interview_speakers.mp3');
  });
}

btnProcess.addEventListener('click', () => {
  processAudio(false);
});

// Project Selector notification
if (projectSelect) {
  projectSelect.addEventListener('change', () => {
    console.log('[Project Switch] Active workspace:', projectSelect.value);
  });
}

// Copy Summary Button
if (btnCopySummary) {
  btnCopySummary.addEventListener('click', () => {
    if (pExecSummary.textContent) {
      navigator.clipboard.writeText(pExecSummary.textContent);
      const originalText = btnCopySummary.textContent;
      btnCopySummary.textContent = '✅ Көшірілді!';
      setTimeout(() => { btnCopySummary.textContent = originalText; }, 2000);
    }
  });
}

function setStep(stepEl, state) {
  stepEl.classList.remove('active', 'done');
  if (state) stepEl.classList.add(state);
}

// 5. Processing Pipeline
async function processAudio(sampleName = false) {
  btnProcess.disabled = true;
  btnDemo.disabled = true;
  if (btnDemoInterview) btnDemoInterview.disabled = true;

  btnProcessIcon.textContent = '⏳';
  btnProcessText.textContent = 'Талдау жүріп жатыр...';

  setStep(step1, 'done');
  setStep(step2, 'active');
  setStep(step3, '');
  setStep(step4, '');

  if (silenceAlertBanner) silenceAlertBanner.style.display = 'none';

  const formData = new FormData();
  if (typeof sampleName === 'string') {
    formData.append('use_sample', sampleName);
  } else if (selectedFile) {
    formData.append('file', selectedFile);
  } else {
    formData.append('use_sample', 'demo_meeting_2min.mp3');
  }

  // Pass speaker setting (0 = auto-detect)
  const spkVal = numSpeakersSelect ? parseInt(numSpeakersSelect.value, 10) : 0;
  formData.append('num_speakers', isNaN(spkVal) ? 0 : spkVal);

  try {
    // Visual step progression
    setTimeout(() => { if (btnProcess.disabled) { setStep(step2, 'done'); setStep(step3, 'active'); } }, 5000);
    setTimeout(() => { if (btnProcess.disabled) { setStep(step3, 'done'); setStep(step4, 'active'); } }, 12000);

    const res = await fetch('/api/transcribe', {
      method: 'POST',
      body: formData
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'HTTP қате: ' + res.status);
    }

    const data = await res.json();

    setStep(step2, 'done');
    setStep(step3, 'done');
    setStep(step4, 'done');

    renderResults(data);

  } catch (err) {
    alert('Өңдеу кезінде қате орын алды: ' + err.message);
    setStep(step2, '');
    setStep(step3, '');
    setStep(step4, '');
  } finally {
    btnProcess.disabled = false;
    btnDemo.disabled = false;
    if (btnDemoInterview) btnDemoInterview.disabled = false;
    btnProcessIcon.textContent = '🚀';
    btnProcessText.textContent = 'Хаттаманы қайта өңдеу';
  }
}

// 6. Render Results
function renderResults(data) {
  // Telemetry Bar
  if (data.meta) {
    metaStats.style.display = 'flex';
    statDuration.textContent = Math.round(data.meta.duration) + 'с';
    statProcTime.textContent = data.meta.processing_time.toFixed(1) + 'с';
    statSpeedup.textContent = data.meta.speedup_ratio.toFixed(1) + 'x';
    if (statLang) statLang.textContent = (data.meta.language || 'kk').toUpperCase();
  }

  // Export panel
  exportPanel.style.display = 'flex';

  // Silence alert
  if (!data.has_speech && data.warning) {
    if (silenceAlertBanner) {
      silenceAlertBanner.style.display = 'flex';
      silenceAlertText.textContent = data.warning;
    }
  } else {
    if (silenceAlertBanner) silenceAlertBanner.style.display = 'none';
  }

  // Protocol
  currentProtocol = data.protocol;
  protocolPlaceholder.style.display = 'none';
  protocolBody.style.display = 'flex';

  pExecSummary.textContent = data.protocol.executive_summary || 'Түйіндеме анықталмады.';

  // Decisions
  pDecisions.innerHTML = '';
  if (data.protocol.decisions && data.protocol.decisions.length > 0) {
    data.protocol.decisions.forEach(d => {
      const li = document.createElement('li');
      li.textContent = d;
      pDecisions.appendChild(li);
    });
  } else {
    pDecisions.innerHTML = '<li style="color: var(--text-dim); list-style: none;">Шешімдер тіркелмеді.</li>';
  }

  // Open questions
  pOpenQuestions.innerHTML = '';
  const questions = data.protocol.open_questions || [];
  const risks = data.protocol.risks_and_blockers || [];
  const combined = [...questions, ...risks];

  if (combined.length > 0) {
    combined.forEach(q => {
      const li = document.createElement('li');
      li.textContent = q;
      pOpenQuestions.appendChild(li);
    });
  } else {
    pOpenQuestions.innerHTML = '<li style="color: var(--text-dim); list-style: none;">Ашық сұрақтар анықталмады.</li>';
  }

  // Topics
  pTopics.innerHTML = '';
  if (data.protocol.topics && data.protocol.topics.length > 0) {
    data.protocol.topics.forEach(t => {
      const div = document.createElement('div');
      div.className = 'topic-item';
      div.innerHTML = '<strong>' + escapeHtml(t.topic) + ':</strong> ' + escapeHtml(t.thesis);
      pTopics.appendChild(div);
    });
  } else {
    pTopics.innerHTML = '<p style="color: var(--text-dim);">Тақырыптар анықталмады.</p>';
  }

  // Action Items
  renderTasks(data.protocol.action_items || []);

  // Transcript
  currentSegments = data.segments || [];
  renderTranscript(currentSegments);
}

function renderTasks(tasks) {
  tasksTableBody.innerHTML = '';
  const count = tasks ? tasks.length : 0;
  taskCountBadge.textContent = count + ' тапсырма';
  if (tabTaskCountPill) tabTaskCountPill.textContent = count;

  if (!tasks || tasks.length === 0) {
    tasksTableBody.innerHTML = '<tr><td colspan="5" class="table-empty">Тапсырмалар анықталмады (сөйлеу жоқ)</td></tr>';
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
    transcriptContainer.innerHTML = '<p class="table-empty">Аудиожазбада анық сөз немесе сөйлеу фрагменттері анықталмады</p>';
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

    // Speaker color class
    let spkClass = 'spk-1';
    if (safeSpeaker.includes('2')) spkClass = 'spk-2';
    else if (safeSpeaker.includes('3')) spkClass = 'spk-3';

    bubble.innerHTML = 
      '<div class="speaker-header">' +
        '<span class="speaker-chip ' + spkClass + '" title="Есімін өзгерту үшін басыңыз" onclick="renameSpeaker(\'' + safeSpeaker + '\')">👤 ' + safeSpeaker + ' ✏️</span>' +
        '<span>' + m1 + ':' + s1 + ' — ' + m2 + ':' + s2 + '</span>' +
      '</div>' +
      '<p style="font-size: 0.88rem; line-height: 1.55; margin-top: 0.35rem; color: #E2E8F0;">' + safeText + '</p>';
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
    alert('Спикер атын өзгерту сәтсіз аяқталды: ' + err.message);
  }
};

// 7. Interactive RAG Chat
btnChatSend.addEventListener('click', sendChat);
chatInput.addEventListener('keypress', e => {
  if (e.key === 'Enter') sendChat();
});

window.askQuickQuery = function(questionText) {
  chatInput.value = questionText;
  sendChat();
};

async function sendChat() {
  const q = chatInput.value.trim();
  if (!q) return;

  appendChatMsg('user', q);
  chatInput.value = '';

  if (!currentSegments || currentSegments.length === 0) {
    appendChatMsg('assistant', 'Аудиожазба әлі өңделмеді немесе сөйлеу анықталмады. Алдымен аудионы өңдеп алыңыз.');
    return;
  }

  const loadingMsg = appendChatMsg('assistant', 'Транскрипт бойынша ізделуде...');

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
      citeHtml = data.sources.map(s => {
        const timeTag = s.time || s.timestamp || '00:00';
        return (
          '<div class="chat-citation-card">' +
            '<div class="citation-meta">📌 [' + escapeHtml(timeTag) + '] ' + escapeHtml(s.speaker) + '</div>' +
            '<div>&ldquo;' + escapeHtml(s.text) + '&rdquo;</div>' +
          '</div>'
        );
      }).join('');
    }
    appendChatMsg('assistant', text, citeHtml);
  } catch (err) {
    loadingMsg.textContent = 'Қате орын алды: ' + err.message;
  }
}

function appendChatMsg(role, text, extraHtml = '') {
  const div = document.createElement('div');
  div.className = 'chat-bubble ' + (role === 'user' ? 'user-bubble' : 'assistant-bubble');
  
  const headerHtml = role === 'assistant' 
    ? '<div class="bubble-header"><span class="bot-avatar">🤖</span><span class="bot-name">STEELY AI</span></div>'
    : '';

  div.innerHTML = headerHtml + '<div>' + escapeHtml(text).replace(/\n/g, '<br>') + '</div>' + extraHtml;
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