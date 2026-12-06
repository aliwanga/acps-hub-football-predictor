// Accounts: sign up, sign in, saved favourite teams and prediction history.
// Uses Firebase (loaded only when firebase-config.js is filled in).
const cfg = window.FIREBASE_CONFIG;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const V = '10.12.2';
const MAX_FAV = 40, MAX_HIST = 30;

const MESSAGES = {
  'auth/invalid-credential': 'Wrong email or password.', 'auth/wrong-password': 'Wrong email or password.',
  'auth/user-not-found': 'Wrong email or password.', 'auth/invalid-email': 'That email address is not valid.',
  'auth/email-already-in-use': 'An account with this email already exists. Try signing in.',
  'auth/weak-password': 'Choose a password with at least 8 characters.',
  'auth/too-many-requests': 'Too many attempts. Wait a few minutes and try again.',
  'auth/network-request-failed': 'No internet connection.', 'auth/unauthorized-domain':
  'This website address is not authorised in Firebase yet (see the setup steps).'
};

if (cfg && cfg.apiKey) start().catch(e => console.warn('Accounts unavailable:', e));

async function start() {
  const base = `https://www.gstatic.com/firebasejs/${V}/`;
  const [{initializeApp}, A, F] = await Promise.all([import(base + 'firebase-app.js'),
    import(base + 'firebase-auth.js'), import(base + 'firebase-firestore.js')]);
  const app = initializeApp(cfg), auth = A.getAuth(app), db = F.getFirestore(app);
  let user = null, profile = {favourites: [], history: []}, mode = 'in';

  const ref = () => F.doc(db, 'users', user.uid);
  async function loadProfile() {
    try {
      const snap = await F.getDoc(ref());
      const d = snap.exists() ? snap.data() : {};
      profile = {favourites: d.favourites || [], history: d.history || []};
    } catch (e) { console.warn(e); profile = {favourites: [], history: []}; $('acct-note').textContent = 'Could not load your saved data.'; }
  }
  async function saveProfile() {
    try { await F.setDoc(ref(), {...profile, updated: new Date().toISOString()}); $('acct-note').textContent = ''; }
    catch (e) { console.warn(e); $('acct-note').textContent = 'Could not save. Check your connection.'; }
  }

  // ---------- header button + dialog
  $('acct-bar').hidden = false;
  $('acct-open').addEventListener('click', () => { if (user) { $('account').open = !$('account').open; $('account').scrollIntoView({behavior: 'smooth'}); } else openDialog('in'); });
  $('auth-close').addEventListener('click', () => $('auth-dlg').close());
  function openDialog(m) { setMode(m); $('auth-err').textContent = ''; $('auth-info').textContent = ''; $('auth-dlg').showModal(); }
  function setMode(m) {
    mode = m;
    $('auth-title').textContent = m === 'in' ? 'Sign in' : 'Create account';
    $('auth-submit').textContent = m === 'in' ? 'Sign in' : 'Sign up';
    $('auth-switch').textContent = m === 'in' ? 'New here? Create an account' : 'Already have an account? Sign in';
    $('auth-forgot').hidden = m !== 'in';
    $('auth-pass').autocomplete = m === 'in' ? 'current-password' : 'new-password';
  }
  $('auth-switch').addEventListener('click', () => setMode(mode === 'in' ? 'up' : 'in'));
  const fail = e => { if (e.code === 'auth/popup-closed-by-user' || e.code === 'auth/cancelled-popup-request') return;
    $('auth-err').textContent = MESSAGES[e.code] || 'Something went wrong. Please try again.'; console.warn(e); };

  $('auth-form').addEventListener('submit', async ev => {
    ev.preventDefault(); $('auth-err').textContent = ''; $('auth-info').textContent = '';
    const email = $('auth-email').value.trim(), pass = $('auth-pass').value;
    if (mode === 'up' && pass.length < 8) { $('auth-err').textContent = MESSAGES['auth/weak-password']; return; }
    $('auth-submit').disabled = true;
    try {
      if (mode === 'up') { const c = await A.createUserWithEmailAndPassword(auth, email, pass); A.sendEmailVerification(c.user).catch(() => {}); }
      else await A.signInWithEmailAndPassword(auth, email, pass);
      $('auth-pass').value = ''; $('auth-dlg').close();
    } catch (e) { fail(e); }
    $('auth-submit').disabled = false;
  });
  $('auth-google').addEventListener('click', async () => {
    $('auth-err').textContent = '';
    try { await A.signInWithPopup(auth, new A.GoogleAuthProvider()); $('auth-dlg').close(); } catch (e) { fail(e); }
  });
  $('auth-forgot').addEventListener('click', async () => {
    const email = $('auth-email').value.trim();
    if (!email) { $('auth-err').textContent = 'Type your email above first.'; return; }
    try { await A.sendPasswordResetEmail(auth, email); $('auth-err').textContent = ''; $('auth-info').textContent = 'If an account exists, a reset link has been sent.'; }
    catch (e) { fail(e); }
  });
  $('acct-out').addEventListener('click', () => A.signOut(auth));

  // ---------- signed-in panel
  function renderPanel() {
    $('acct-open').textContent = user ? '👤 ' + (user.displayName || user.email.split('@')[0]) : 'Sign in';
    $('account').hidden = !user;
    window.acpsFavourites = user ? new Set(profile.favourites) : new Set();
    $('fav-only-row').hidden = !user || !profile.favourites.length;
    if (!user) { $('fav-only').checked = false; window.acpsFavOnly = false; }
    if (window.acpsRefresh) window.acpsRefresh();
    if (!user) return;
    $('acct-email').textContent = user.email + (user.emailVerified ? '' : ' (not verified yet: check your inbox)');
    $('fav-list').innerHTML = profile.favourites.length ? profile.favourites.map((t, i) =>
      `<span class="chip">${esc(t)} <a href="#" data-rm="${i}" aria-label="Remove ${esc(t)}" style="color:var(--bad);text-decoration:none">✕</a></span>`).join(' ')
      : '<span class="mut">None yet. Add teams to filter the daily list.</span>';
    $('hist-list').innerHTML = profile.history.length ? '<table>' + profile.history.map(h =>
      `<tr><td>${esc(h.home)} v ${esc(h.away)}</td><td>${esc(h.pick)}</td><td class="mut">${esc(h.date)}</td></tr>`).join('') + '</table>'
      : '<span class="mut">Predictions you run with “Predict any match” appear here.</span>';
  }
  $('fav-add').addEventListener('click', async () => {
    const t = $('fav-input').value.trim(), known = [...$('teams').options].map(o => o.value);
    if (!user || !t) return;
    const name = known.find(k => k.toLowerCase() === t.toLowerCase());
    if (!name) { $('acct-note').textContent = 'Pick a team name from the suggestions.'; return; }
    if (!profile.favourites.includes(name) && profile.favourites.length < MAX_FAV) profile.favourites.push(name);
    $('fav-input').value = ''; $('acct-note').textContent = ''; renderPanel(); await saveProfile();
  });
  $('fav-list').addEventListener('click', async e => {
    const i = e.target.dataset.rm; if (i === undefined) return; e.preventDefault();
    profile.favourites.splice(+i, 1); renderPanel(); await saveProfile();
  });
  $('fav-only').addEventListener('change', e => { window.acpsFavOnly = e.target.checked; if (window.acpsRefresh) window.acpsRefresh(); });
  $('hist-clear').addEventListener('click', async () => { profile.history = []; renderPanel(); await saveProfile(); });

  window.acpsOnPredict = async d => {                      // called by the page after each prediction
    if (!user) return;
    const p = d.probabilities || {}, pick = d.pick || '';
    const label = {home_win: 'Home win', draw: 'Draw', away_win: 'Away win'}[pick] || pick;
    profile.history.unshift({home: $('home').value.trim(), away: $('away').value.trim(), pick: `${label} ${p[pick] ?? ''}%`,
                             date: new Date().toISOString().slice(0, 10)});
    profile.history = profile.history.slice(0, MAX_HIST); renderPanel(); await saveProfile();
  };

  A.onAuthStateChanged(auth, async u => {
    user = u; profile = {favourites: [], history: []};
    if (u) await loadProfile();
    renderPanel();
  });
}
