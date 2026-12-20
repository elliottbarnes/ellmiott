// Rebuild the small action model using the same CPU trainer as the browser.
import {readFileSync, writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import vm from 'node:vm';
import {createTrainer, prepareCorpus} from '../site/trainer-core.js';
import {TinyGPT, randomSource} from '../site/engine.js';
import {beaconText, examples, predictAction} from '../site/beacon.js';

const module = {exports: {}};
const bundle = readFileSync(new URL('../site/vendor/tf.min.js', import.meta.url), 'utf8');
vm.runInThisContext('(function(exports,require,module){' + bundle + '\n})')(
  module.exports, createRequire(import.meta.url), module,
);
const tf = module.exports;
await tf.setBackend('cpu');
await tf.ready();
const trainer = createTrainer(tf, prepareCorpus(beaconText()), 42);
const random = randomSource(43);
const steps = 300;
for (let i = 0; i < steps; i++) trainer.step(random);
const checkpoint = trainer.export(steps);
trainer.dispose();
const model = new TinyGPT(checkpoint);
for (const example of examples) {
  const {observation, token, probability} = predictAction(model, example.startsWith('night'), example.includes('1'));
  console.log(observation, token, probability);
  if (observation + token !== example) throw Error('Unexpected prediction on ' + example);
}
writeFileSync(new URL('../site/models/beacon.json', import.meta.url), JSON.stringify(checkpoint) + '\n');
