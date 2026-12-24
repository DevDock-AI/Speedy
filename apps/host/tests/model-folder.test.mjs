import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, parse } from 'node:path';
import { alignModels, dataFolderFromPick, isDriveRoot, libraryFolderFromPick, makeFolder, rememberDataFolder, syncDataFolder, readDataFolder, terminalSettingsFile } from '../server/model-folder.mjs';
import { nativeFixture } from './helpers/native-fixture.mjs';

const scratch = t => { const dir = realpathSync(mkdtempSync(join(tmpdir(), 'speedy-folder-'))); t.after(() => rmSync(dir, { recursive: true, force: true })); return dir; };

test('a whole drive is not filled with models: it becomes Speedy (data) and Speedy/Models (library)', () => {
  const root = parse(tmpdir()).root;
  assert.equal(isDriveRoot(root), true);
  assert.equal(isDriveRoot(tmpdir()), false);
  assert.deepEqual(dataFolderFromPick(root), { path: join(root, 'Speedy'), note: `${root} is a whole drive, so the models go in ${join(root, 'Speedy')}.` });
  assert.equal(libraryFolderFromPick(root).path, join(root, 'Speedy', 'Models'));
  assert.deepEqual(dataFolderFromPick(tmpdir()), { path: tmpdir(), note: null });
  assert.deepEqual(libraryFolderFromPick(tmpdir()), { path: tmpdir(), note: null });
});

test('a folder that cannot be made is said in words', t => {
  const dir = scratch(t);
  writeFileSync(join(dir, 'a-file'), 'x');
  assert.throws(() => makeFolder(join(dir, 'a-file', 'Speedy')), /Speedy could not create .*Choose another folder\./);
  assert.equal(makeFolder(join(dir, 'new', 'Speedy')), join(dir, 'new', 'Speedy'));
  assert.equal(existsSync(join(dir, 'new', 'Speedy')), true);
});

test('models and Models are one folder; a disk that cannot hold the link gets a plain models folder', t => {
  const dir = scratch(t), library = join(dir, 'Models');
  mkdirSync(library);
  const refuses = () => { throw Object.assign(new Error('EPERM: operation not permitted, symlink'), { code: 'EPERM' }); };
  const result = alignModels(dir, library, { link: refuses });
  assert.equal(result.linked, false);
  assert.equal(existsSync(join(dir, 'models')), true);
  // where the names are one folder already (Windows, macOS) nothing is made; where a link works it is used
  const other = scratch(t);
  const calls = [];
  assert.equal(alignModels(other, join(other, 'Models'), { link: (...args) => { calls.push(args); } }).linked, true);
  assert.equal(calls.length, 1);
  assert.equal(calls[0][1], join(other, 'models'));
});

test('the data folder is written into the Control settings file, merged and only when it changes', t => {
  const dir = scratch(t), file = join(dir, 'config', 'app-settings.json');
  assert.equal(rememberDataFolder(file, 'D:\\Speedy'), true);
  assert.equal(JSON.parse(readFileSync(file, 'utf8')).data_dir, 'D:\\Speedy');
  writeFileSync(file, JSON.stringify({ installs: ['C:\\x'], data_dir: 'C:\\old' }));
  assert.equal(rememberDataFolder(file, 'D:\\Speedy'), true);
  assert.deepEqual(JSON.parse(readFileSync(file, 'utf8')).installs, ['C:\\x']);
  assert.equal(rememberDataFolder(file, 'D:\\Speedy'), false);
  writeFileSync(file, '\uFEFF{"data_dir":"E:\\\\Speedy","installs":[]}');
  assert.equal(rememberDataFolder(file, 'E:\\Speedy'), false);
  writeFileSync(file, 'not json');
  assert.equal(rememberDataFolder(file, 'F:\\Speedy'), true);
  assert.equal(rememberDataFolder('', 'F:\\Speedy'), false);
});

test('choosing a folder that is gone or cannot be written says so in words', async t => {
  const f = nativeFixture();
  t.after(() => f.cleanup());
  await f.control.refresh();
  assert.throws(() => f.control.setDownloadDirectory(join(f.repo, 'not-there')), /That folder does not exist\. Check the path, or that the drive is connected\./);
  assert.throws(() => f.control.setDownloadDirectory(join(f.repo, 'setup.py')), /Choose a folder, not a file\./);
});

test('Windows: a drive picked as D:\\ becomes D:\\Speedy, and the person is not asked for a different folder', { skip: process.platform !== 'win32' }, async t => {
  const dir = scratch(t);
  const letter = 'QRSTUVWXYZ'.split('').find(l => !existsSync(`${l}:\\`));
  assert.ok(letter, 'a free drive letter');
  execFileSync('subst', [`${letter}:`, dir]);
  t.after(() => { try { execFileSync('subst', [`${letter}:`, '/D']); } catch { /* gone */ } });
  const f = nativeFixture();
  t.after(() => f.cleanup());
  await f.control.refresh();
  f.control.setDownloadDirectory(`${letter}:\\`);
  const shown = f.control.state().downloadDirectory;
  assert.equal(shown.toLowerCase(), `${letter}:\\Speedy`.toLowerCase());
  assert.equal(existsSync(join(dir, 'Speedy')), true);
  assert.equal(readdirNames(dir).includes('Speedy'), true);
});

function readdirNames(dir) { return execFileSync('cmd', ['/c', 'dir', '/b', dir]).toString().split(/\r?\n/).filter(Boolean); }

test('Windows: the model library on a whole drive goes to X:\\Speedy\\Models', { skip: process.platform !== 'win32' }, t => {
  const dir = scratch(t), home = scratch(t);
  const letter = 'QRSTUVWXYZ'.split('').find(l => !existsSync(`${l}:\\`));
  execFileSync('subst', [`${letter}:`, dir]);
  t.after(() => { try { execFileSync('subst', [`${letter}:`, '/D']); } catch { /* gone */ } });
  const cwd = fileURLToPath(new URL('..', import.meta.url));
  const drive = `${letter}:\\`;
  const run = spawnSync(process.execPath, ['--input-type=module', '-e', `const store=await import('./server/store.mjs');console.log(store.validateModelsDirectory(${JSON.stringify(drive)}));`],
    { cwd, env: { ...process.env, SPEEDY_HOME: home, SPEEDY_MODELS_DIR: join(home, 'models') }, encoding: 'utf8' });
  assert.equal(run.status, 0, run.stderr);
  assert.equal(run.stdout.trim().toLowerCase(), `${drive}Speedy\\Models`.toLowerCase());
  assert.equal(existsSync(join(dir, 'Speedy', 'Models')), true);
});

test('the app and the Terminal share one models folder: the one changed last wins, the other file follows, nothing moves', t => {
  const dir = scratch(t), appFile = join(dir, 'app-settings.json'), terminalFile = join(dir, 'roaming', 'settings.json');
  const c = join(dir, 'on-c'), d = join(dir, 'on-d');
  mkdirSync(c); mkdirSync(d);
  const seed = (file, folder, at) => { mkdirSync(join(file, '..'), { recursive: true }); writeFileSync(file, JSON.stringify({ data_dir: folder, data_dir_at: at, installs: ['keep'] })); };
  // the Terminal chose D: after the app chose C:
  seed(appFile, c, 1000); seed(terminalFile, d, 2000);
  assert.deepEqual(syncDataFolder({ appFile, terminalFile }), { folder: d, from: 'terminal' });
  assert.deepEqual(readDataFolder(appFile), { folder: d, at: 2000 });
  assert.deepEqual(JSON.parse(readFileSync(appFile, 'utf8')).installs, ['keep']);
  assert.deepEqual(syncDataFolder({ appFile, terminalFile }), { folder: d, from: null });
  // the app chose C: later
  seed(appFile, c, 3000);
  assert.deepEqual(syncDataFolder({ appFile, terminalFile }), { folder: c, from: 'app' });
  assert.deepEqual(readDataFolder(terminalFile), { folder: c, at: 3000 });
  // the Terminal has none: nothing is written there; the app has none: it takes the Terminal's
  const lone = join(dir, 'lone.json');
  assert.deepEqual(syncDataFolder({ appFile: join(dir, 'none.json'), terminalFile: lone }), { folder: null, from: null });
  assert.equal(existsSync(lone), false);
  seed(lone, d, 10);
  assert.deepEqual(syncDataFolder({ appFile: join(dir, 'none.json'), terminalFile: lone }), { folder: d, from: 'terminal' });
  // the app's preference (native-host.json) counts when its file names none
  assert.deepEqual(syncDataFolder({ appFile: join(dir, 'none2.json'), terminalFile: lone, app: { folder: c, at: 99 } }), { folder: c, from: 'app' });
  // a Terminal folder on a disk that is not there is never adopted
  seed(terminalFile, join(dir, 'unplugged'), 9999); seed(appFile, c, 5);
  assert.deepEqual(syncDataFolder({ appFile, terminalFile }), { folder: c, from: 'app' });
  assert.equal(readdirSyncSafe(c), 0);
});
const readdirSyncSafe = folder => execFileSync(process.execPath, ['-e', `console.log(require('fs').readdirSync(${JSON.stringify(folder)}).length)`]).toString().trim() * 1;

test('the Terminal settings file is where setup.py and Control keep it', () => {
  assert.equal(terminalSettingsFile({ APPDATA: 'C:\R' }, 'win32'), join('C:\R', 'Speedy', 'settings.json'));
  assert.equal(terminalSettingsFile({ XDG_CONFIG_HOME: '/x' }, 'linux'), join('/x', 'speedy', 'settings.json'));
  assert.equal(terminalSettingsFile({ SPEEDY_TERMINAL_SETTINGS_FILE: '/t.json' }, 'linux'), '/t.json');
});
