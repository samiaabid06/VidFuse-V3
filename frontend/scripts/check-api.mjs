// Compares the frontend's API assumptions with the running backend's OpenAPI schema.
// Reads the schema only: it creates no accounts and sends no credentials.
const base = (process.argv[2] || 'http://127.0.0.1:8000').replace(/\/+$/, '');

let schema;
for (const path of ['/openapi.json', '/api/v1/openapi.json']) {
  try {
    const res = await fetch(base + path);
    if (res.ok) {
      schema = await res.json();
      break;
    }
  } catch {
    console.error(`Cannot reach ${base}. Start the backend first.`);
    process.exit(1);
  }
}
if (!schema) {
  console.error('No OpenAPI schema found (docs may be disabled). Check the Phase 2 schemas by hand.');
  process.exit(1);
}

const resolve = (s) => (s?.$ref ? schema.components.schemas[s.$ref.split('/').pop()] : s);
const contract = (await import('node:fs')).readFileSync(new URL('../src/api/contract.ts', import.meta.url), 'utf8');
const encoding = contract.match(/LOGIN_ENCODING[^=]*=\s*'(json|form)'/)?.[1];
let problems = 0;
const report = (ok, message) => {
  console.log(`${ok ? 'OK  ' : 'FIX '} ${message}`);
  if (!ok) problems += 1;
};

function checkBody(path, mediaType, sent) {
  const operation = schema.paths[path]?.post;
  if (!operation) return report(false, `POST ${path} is not in the schema`);
  const content = operation.requestBody?.content ?? {};
  if (!content[mediaType]) {
    return report(false, `${path} expects ${Object.keys(content).join(', ') || 'no body'}, frontend sends ${mediaType}`);
  }
  const body = resolve(content[mediaType].schema) ?? {};
  const unmet = (body.required ?? []).filter((field) => !sent.includes(field));
  const unknown = sent.filter((field) => !(field in (body.properties ?? {})));
  report(!unmet.length && !unknown.length,
    `${path} fields: backend has [${Object.keys(body.properties ?? {})}], required [${body.required ?? []}], frontend sends [${sent}]`);
}

checkBody('/api/v1/auth/register', 'application/json', ['name', 'email', 'password']);
if (encoding === 'form') checkBody('/api/v1/auth/login', 'application/x-www-form-urlencoded', ['username', 'password']);
else checkBody('/api/v1/auth/login', 'application/json', ['email', 'password']);
report(Boolean(schema.paths['/api/v1/auth/me']?.get), 'GET /api/v1/auth/me exists');

// Password length limits are printed so they can be matched with contract.ts.
const registerSchema = resolve(schema.paths['/api/v1/auth/register']?.post?.requestBody?.content?.['application/json']?.schema);
const password = registerSchema?.properties?.password;
if (password) console.log(`INFO backend password rules: min ${password.minLength ?? 'none'}, max ${password.maxLength ?? 'none'}`);

process.exit(problems ? 1 : 0);

