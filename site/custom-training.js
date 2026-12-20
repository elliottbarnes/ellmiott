import {prepareCorpus, customManifest} from './trainer-core.js';
import {beaconText} from './beacon.js';
import {drawHarbour} from './harbour.js';

const $ = id => document.getElementById(id);
const editor = $('custom-text');
const example = $('custom-example');
const controls = [editor, example, $('custom-file'), $('custom-steps'), $('custom-seed'), $('custom-import')];
const drafts = {
  story: `the fog rolls in.
the tide rolls out.
the fog rolls out.
the tide rolls in.
`.repeat(15),
  beacon: beaconText(),
  blank: '',
};
let source;
let worker = null;
let checkpoint = null;
let savedPrompt = '';
let revision = 0;
let fileRevision = 0;

function status(text) {
  $('custom-status').textContent = text;
}

function busy(value) {
  for (const control of controls) control.disabled = value;
  $('custom-start').disabled = value;
  $('custom-stop').hidden = !worker;
  $('custom-stop').disabled = false;
  $('checkpoint-actions').hidden = !checkpoint;
  $('custom-use').disabled = $('custom-download').disabled = value || !checkpoint;
  $('run-size').hidden = value;
}

function prompt() {
  if (source === 'beacon') return 'night 0>';
  return Array.from((editor.value.trimStart() || editor.value).slice(0, 16)).slice(0, 8).join('');
}

function inspect() {
  if (!checkpoint) $('sample-context').textContent = prompt() || '…';
  else status('The last model is ready to use or download. Train again to replace it.');
  try {
    const corpus = prepareCorpus(editor.value);
    $('custom-stats').textContent = corpus.characters.toLocaleString() + ' characters · ' + corpus.vocab.length + ' distinct';
    if (!checkpoint) $('custom-vocab').textContent = corpus.vocab.map(c => c === '\n' ? '↵' : c === ' ' ? '␣' : c).join(' ');
    return true;
  } catch (error) {
    $('custom-stats').textContent = error.message;
    if (!checkpoint) $('custom-vocab').textContent = '';
    return false;
  }
}

function showSize() {
  $('run-size').textContent = $('custom-steps').value + ' steps';
}

function loadDraft(next) {
  fileRevision++;
  if (source) drafts[source] = editor.value;
  source = next;
  example.value = next;
  editor.value = drafts[next];
  $('custom-steps').value = next === 'beacon' ? '300' : '150';
  $('custom-data-help').textContent = {
    story: 'Edit the verse or paste your own writing. The verse repeats to make patterns easier to learn.',
    beacon: '0 is off and 1 is on. Teach the agent to switch on (+), switch off (-) or stop (.).',
    blank: 'Use 400–200,000 characters, including 2–256 distinct characters.',
  }[next];
  showSize();
  inspect();
}

function clearMeasurements() {
  $('custom-history').replaceChildren();
  $('custom-progress').value = 0;
  $('custom-train-loss').textContent = $('custom-validation-loss').textContent = '—';
  $('samples').hidden = true;
  $('sample-before').textContent = $('sample-after').textContent = '';
  $('try-agent').hidden = true;
}

function showProgress(data) {
  $('custom-progress').max = data.steps;
  $('custom-progress').value = data.step;
  const train = data.train_loss.toFixed(3);
  const validation = data.validation_loss.toFixed(3);
  $('custom-train-loss').textContent = train;
  $('custom-validation-loss').textContent = validation;
  const row = document.createElement('tr');
  for (const value of [data.step, train, validation]) {
    const cell = document.createElement('td');
    cell.textContent = value;
    row.append(cell);
  }
  $('custom-history').append(row);
  $('custom-history-scroll').scrollTop = $('custom-history-scroll').scrollHeight;
  if (data.sample !== undefined) {
    $('samples').hidden = false;
    $(data.step === 0 ? 'sample-before' : 'sample-after').textContent = data.sample.replaceAll('\n', '↵');
  }
}

editor.addEventListener('input', () => {
  fileRevision++;
  inspect();
});
example.addEventListener('change', () => loadDraft(example.value));
$('custom-steps').addEventListener('change', showSize);
$('train-beacon').addEventListener('click', () => {
  if (!example.disabled && source !== 'beacon') loadDraft('beacon');
  $('train-your-own').scrollIntoView();
  if (worker) $('custom-stop').focus({preventScroll: true});
  else editor.focus({preventScroll: true});
});

$('custom-file').addEventListener('change', async () => {
  const ticket = ++fileRevision;
  const file = $('custom-file').files[0];
  if (!file) return;
  try {
    if (file.size > 1000000) throw Error('Choose a text file up to 1 MB.');
    const text = new TextDecoder('utf-8', {fatal: true}).decode(await file.arrayBuffer());
    if (ticket !== fileRevision) return;
    loadDraft('blank');
    editor.value = text;
    inspect();
  } catch (error) {
    if (ticket === fileRevision) status(error.message);
  } finally {
    $('custom-file').value = '';
  }
});

function offerAgent() {
  if (checkpoint.training_run?.task !== 'beacon') return;
  window.dispatchEvent(new CustomEvent('ellmiott:beacon', {detail: {checkpoint}}));
  $('try-agent').hidden = false;
}

function finish(message) {
  revision++;
  worker?.terminate();
  worker = null;
  if (!checkpoint) {
    $('sample-heading').textContent = 'Training ended.';
    drawHarbour($('training-scene'), false, false);
  }
  busy(false);
  status(message);
}

$('custom-start').addEventListener('click', () => {
  if (!inspect()) {
    editor.focus();
    return;
  }
  if (!$('custom-seed').checkValidity()) {
    $('training-options').open = true;
    $('custom-seed').reportValidity();
    return;
  }
  const ticket = ++revision;
  fileRevision++;
  const context = prompt();
  const steps = Number($('custom-steps').value);
  const seed = Number($('custom-seed').value);
  try {
    worker = new Worker(new URL('./trainer-worker.js', import.meta.url));
    clearMeasurements();
    checkpoint = null;
    inspect();
    busy(true);
    if (window.matchMedia('(max-width: 760px)').matches) {
      $('custom-stop').scrollIntoView({block: 'start'});
    }
    $('sample-context').textContent = context;
    $('sample-heading').textContent = 'Learning your patterns';
    drawHarbour($('training-scene'), true, false);
    status('Starting local training…');
    worker.addEventListener('message', ({data}) => {
      if (ticket !== revision) return;
      if (data.type === 'progress') {
        showProgress(data);
        status('Step ' + data.step + ' of ' + steps + ' · ' + Math.round(data.seconds) + ' seconds');
      } else if (data.type === 'preview') {
        $('sample-after').textContent = data.sample.replaceAll('\n', '↵');
      } else if (data.type === 'complete') {
        checkpoint = data.checkpoint;
        savedPrompt = context;
        if (!checkpoint.step) $('sample-after').textContent = $('sample-before').textContent;
        $('sample-heading').textContent = 'Your model is ready.';
        drawHarbour($('training-scene'), true, true);
        if (source === 'beacon') checkpoint.training_run.task = 'beacon';
        offerAgent();
        finish((data.cancelled ? 'Stopped' : 'Trained') + ' at step ' + checkpoint.step + '. Try a prediction or save the weights before leaving.');
      } else if (data.type === 'error') finish(data.message);
    });
    worker.addEventListener('error', () => {
      if (ticket === revision) finish('Training could not start. Reload the page to retry.');
    });
    worker.postMessage({type: 'train', text: editor.value, steps, seed, context});
  } catch (error) {
    finish(error.message);
  }
});

$('custom-stop').addEventListener('click', () => {
  worker?.postMessage({type: 'cancel'});
  $('custom-stop').disabled = true;
  status('Finishing this update and keeping the weights…');
});

$('custom-use').addEventListener('click', () => {
  if (!checkpoint) return;
  window.dispatchEvent(new CustomEvent('ellmiott:custom-model', {detail: {checkpoint, prompt: savedPrompt}}));
  $('lab').focus({preventScroll: true});
  $('lab').scrollIntoView();
});

$('custom-download').addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(checkpoint)], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'ellmiott-custom.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

$('custom-import').addEventListener('change', async () => {
  const file = $('custom-import').files[0];
  if (!file) return;
  const ticket = ++revision;
  fileRevision++;
  busy(true);
  try {
    if (file.size > 10000000) throw Error('Choose a checkpoint up to 10 MB.');
    const imported = JSON.parse(await file.text());
    const meta = customManifest(imported);
    if (ticket !== revision) return;
    clearMeasurements();
    checkpoint = imported;
    offerAgent();
    savedPrompt = checkpoint.training_run?.task === 'beacon' ? 'night 0>' : imported.vocab.find(c => c.trim()) || imported.vocab[0];
    $('sample-heading').textContent = 'Model reopened.';
    $('sample-context').textContent = savedPrompt;
    $('custom-vocab').textContent = imported.vocab.join(' ');
    for (const row of meta.history) showProgress({...row, steps: Math.max(1, meta.training.steps)});
    status('Use your model to generate text and inspect predictions.');
  } catch (error) {
    if (ticket === revision) status('Could not import. ' + error.message);
  } finally {
    $('custom-import').value = '';
    if (ticket === revision) busy(false);
  }
});

window.addEventListener('pagehide', () => {
  fileRevision++;
  if (worker) finish('Training ended when you left the page. Train again to start a new run.');
});
loadDraft('story');
drawHarbour($('training-scene'), false, false);
busy(false);
