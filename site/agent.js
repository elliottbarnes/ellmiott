import {TinyGPT} from './engine.js';
import {examples, runBeacon} from './beacon.js';
import {drawHarbour} from './harbour.js';

const $ = id => document.getElementById(id);
const result = $('agent-result');
const run = $('run-agent');
let bundledModel;
let trainedModel;
let revision = 0;

function showScene(lit) {
  drawHarbour($('beacon-scene'), $('time-of-day').value === 'night', lit);
  $('lamp-state').textContent = lit ? 'Light on' : 'Light off';
}

function resetScene() {
  revision++;
  showScene($('time-of-day').value === 'day');
  result.textContent = 'Run the agent to see each prediction and tool call.';
  run.disabled = false;
}

const commands = new Map([['+', 'turn on'], ['-', 'turn off'], ['.', 'stop']]);
const outcomes = {
  done: 'The model chose to stop. The light matches the scene.',
  early: 'The model stopped with the light in the wrong state.',
  blocked: 'The harness blocked the switch. The light stayed as it was.',
  invalid: 'Unknown command. The harness stopped the run.',
  limit: 'The harness stopped after three predictions.',
};

run.addEventListener('click', async () => {
  const ticket = ++revision;
  run.disabled = true;
  const night = $('time-of-day').value === 'night';
  const selected = $('use-reference').checked ? null : trainedModel;
  const allowed = $('allow-tool').checked;
  try {
    if (!selected && !bundledModel) {
      result.textContent = 'Loading the lighthouse model…';
      const response = await fetch(new URL('./models/beacon.json', import.meta.url));
      if (!response.ok) throw Error('Could not load model');
      bundledModel = new TinyGPT(await response.json());
    }
    if (ticket !== revision) return;
    // Every replay starts in the same state so toggling access is a fair test.
    const {lit, trace, reason} = runBeacon(selected ?? bundledModel, night, !night, allowed);
    const list = document.createElement('ol');
    for (const {observation, token, tool, probability} of trace) {
      const item = document.createElement('li');
      const reading = observation.endsWith('1>') ? 'Light on' : 'Light off';
      const command = commands.get(token) ?? 'unknown command';
      item.textContent = reading + ' → ' + command + ' (' + (100 * probability).toFixed(1) + '%)';
      if (tool) item.append(' · switch used');
      list.append(item);
    }
    showScene(lit);
    result.replaceChildren(list, outcomes[reason]);
  } catch {
    if (ticket === revision) result.textContent = 'The lighthouse model could not load. Run again to retry.';
  } finally {
    if (ticket === revision) run.disabled = false;
  }
});

$('beacon-examples').textContent = examples.join('\n');
$('time-of-day').addEventListener('change', resetScene);
$('allow-tool').addEventListener('change', resetScene);
$('use-reference').addEventListener('change', () => {
  $('agent-model').textContent = $('use-reference').checked
    ? 'Using the original lighthouse model.'
    : 'Using your lighthouse model.';
  resetScene();
});
window.addEventListener('ellmiott:beacon', ({detail}) => {
  $('agent-choice').hidden = false;
  $('use-reference').checked = false;
  trainedModel = new TinyGPT(detail.checkpoint);
  $('agent-model').textContent = 'Using your lighthouse model from step ' + detail.checkpoint.step + '.';
  resetScene();
});
showScene(false);
