const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const web = path.join(__dirname, '../src/speech_translate/web');

function load(fetchImpl) {
  const elements = new Map();
  const document = {createElement: () => ({}), getElementById(id) {
    if (!elements.has(id)) elements.set(id, {
      files: [], classList: {toggle() {}}, value: id === 'language' ? 'es' : '',
      replaceChildren() {}, querySelector() { return null; }, append() {},
    });
    return elements.get(id);
  }};
  const env = vm.createContext({document, fetch: fetchImpl, Blob, URL, setInterval, clearInterval});
  vm.runInContext(fs.readFileSync(path.join(web, 'recording-review.js'), 'utf8'), env);
  vm.runInContext(fs.readFileSync(path.join(web, 'app.js'), 'utf8'), env);
  return {env, elements, document};
}

function seed(env, document) {
  document.getElementById('translation').children = [{textContent: 'Hola'}, {textContent: 'Adios'}];
  vm.runInContext(`rows = [
    {english: 'Hello.', translation: 'Hola', language: 'es'},
    {english: 'Goodbye.', translation: 'Adios', language: 'es'}];`, env);
}

test('switching language re-translates the English already on screen', async () => {
  const requests = [];
  const {env, elements, document} = load(async (url, req) => {
    if (url === '/api/health') return {ok: true};
    requests.push({url, body: JSON.parse(req.body)});
    return {ok: true, json: async () => ({translations: ['Bonjour', 'Au revoir']})};
  });
  seed(env, document);
  document.getElementById('language').value = 'fr';
  await document.getElementById('language').onchange();
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, '/api/translate/segments');
  assert.deepEqual(requests[0].body, {texts: ['Hello.', 'Goodbye.'], language: 'fr'});
  assert.equal(vm.runInContext('rows[1].translation', env), 'Au revoir');
  assert.equal(vm.runInContext('rows[0].language', env), 'fr');
  assert.equal(document.getElementById('translation').children[0].textContent, 'Bonjour');
  assert.equal(document.getElementById('target-code').textContent, 'FR');
  assert.equal(document.getElementById('language').disabled, false);
});

test('a failed re-translation keeps the previous captions and language', async () => {
  const {env, elements, document} = load(async url => {
    if (url === '/api/health') return {ok: true};
    return {ok: false, json: async () => ({detail: 'Model unavailable'})};
  });
  seed(env, document);
  document.getElementById('language').value = 'de';
  await document.getElementById('language').onchange();
  assert.equal(vm.runInContext('rows[0].translation', env), 'Hola');
  assert.equal(vm.runInContext('rows[0].language', env), 'es');
  assert.equal(document.getElementById('language').value, 'es');
  assert.equal(document.getElementById('error').textContent, 'Model unavailable');
});

test('switching language with no captions makes no request', async () => {
  let calls = 0;
  const {document} = load(async url => { if (url !== '/api/health') calls++; return {ok: true}; });
  document.getElementById('language').value = 'fr';
  await document.getElementById('language').onchange();
  assert.equal(calls, 0);
  assert.equal(document.getElementById('target-name').textContent, 'French translation');
});
