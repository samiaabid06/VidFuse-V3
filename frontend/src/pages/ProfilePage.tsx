import { useAuth } from '../auth/AuthContext';

export function ProfilePage() {
  const { state } = useAuth();
  if (state.status !== 'authenticated') return null;

  const { user } = state;
  const name = user.name;
  const joined = user.created_at ? new Date(user.created_at) : null;

  const rows = [
    ['Name', name],
    ['Email', user.email],
    [
      'Member since',
      joined && !Number.isNaN(joined.getTime())
        ? joined.toLocaleDateString(undefined, { dateStyle: 'long' })
        : null,
    ],
    ['Account status', user.is_active ? 'Active' : 'Inactive'],
  ].filter((row): row is [string, string] => Boolean(row[1]));

  return (
    <div className="profile">
      <h1>Your profile</h1>
      <section className="panel" aria-labelledby="account-title">
        <div className="avatar" aria-hidden="true">
          {(name || user.email).charAt(0).toUpperCase()}
        </div>
        <div>
          <h2 id="account-title">Account</h2>
          <dl>
            {rows.map(([term, value]) => (
              <div key={term}>
                <dt>{term}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>
      <section className="panel panel-note">
        <div>
          <h2>Your session</h2>
          <p className="muted">
            You stay signed in on this tab until you log out or close it. Editing account details is not available yet.
          </p>
        </div>
      </section>
    </div>
  );
}
