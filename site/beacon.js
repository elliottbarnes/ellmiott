// Each example is an observation followed by a single action token.
// Mixing the order prevents the previous line from giving away the next task.
import {randomSource} from './engine.js';

export const examples = ['night 0>+', 'night 1>.', 'day 1>-', 'day 0>.'];

export function beaconText() {
  const random = randomSource(17);
  return Array.from({length: 200}, () => examples[Math.floor(random() * examples.length)] + '\n').join('');
}

export function predictAction(model, night, lit) {
  const observation = (night ? 'night ' : 'day ') + Number(lit) + '>';
  const {baseProbabilities} = model.inspect(observation);
  const probability = Math.max(...baseProbabilities);
  const token = model.vocab[baseProbabilities.indexOf(probability)];
  return {observation, token, probability};
}

// Only a requested switch can change the simulated light. A bad command,
// missing permission or exhausted budget ends this run.
export function runBeacon(model, night, lit, allowed) {
  const trace = [];
  for (let step = 0; step < 3; step++) {
    const prediction = predictAction(model, night, lit);
    trace.push(prediction);
    if (prediction.token === '.') return {trace, lit, reason: lit === night ? 'done' : 'early'};
    if (!['+', '-'].includes(prediction.token)) return {trace, lit, reason: 'invalid'};
    if (!allowed) return {trace, lit, reason: 'blocked'};
    lit = prediction.token === '+';
    prediction.tool = lit ? 'on' : 'off';
  }
  return {trace, lit, reason: 'limit'};
}
