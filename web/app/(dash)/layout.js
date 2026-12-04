'use client';

import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';
import { useEffect, useState } from 'react';
import { useAuth } from '@/lib/auth-context';
import {
  ChatbubblesIcon,
  CloseIcon,
  LogOutIcon,
  MailIcon,
  MenuIcon,
  PeopleIcon,
  ReaderIcon,
  ShieldCheckmarkIcon,
} from '@/components/Icons';

const TRAINER_LINKS = [
  { href: '/clients', label: 'Clients', Icon: PeopleIcon },
  { href: '/programs', label: 'Programs', Icon: ReaderIcon },
  { href: '/messages', label: 'Messages', Icon: ChatbubblesIcon },
  { href: '/invites', label: 'Invites', Icon: MailIcon },
];

const ADMIN_LINKS = [{ href: '/admin', label: 'Admin', Icon: ShieldCheckmarkIcon }];

export default function DashLayout({ children }) {
  const router = useRouter();
  const pathname = usePathname();
  const { user, isLoading, logout } = useAuth();
  // Phone widths: the sidebar becomes a top bar and the links open from a menu button.
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    setMenuOpen(false);
  }, [pathname]);

  useEffect(() => {
    if (isLoading) return;
    if (!user || user.role === 'client') {
      router.replace('/login');
    }
  }, [user, isLoading, router]);

  if (isLoading || !user || user.role === 'client') {
    return null;
  }

  const links = [
    ...(user.role === 'trainer' || user.role === 'admin' ? TRAINER_LINKS : []),
    ...(user.role === 'admin' ? ADMIN_LINKS : []),
  ];

  return (
    <div className="shell">
      <aside className={`sidebar ${menuOpen ? 'open' : ''}`}>
        <div className="sidebar-top">
          <div className="logo">
            Coach<span>Vision</span>
          </div>
          <button
            type="button"
            className="menu-button"
            aria-expanded={menuOpen}
            aria-controls="dash-nav"
            onClick={() => setMenuOpen((open) => !open)}
          >
            {menuOpen ? <CloseIcon /> : <MenuIcon />}
            {menuOpen ? 'Close' : 'Menu'}
          </button>
        </div>
        <nav id="dash-nav" className="sidebar-nav" aria-label="Dashboard">
        {links.map(({ href, label, Icon }) => (
          <Link
            key={href}
            href={href}
            className={`nav-link ${pathname.startsWith(href) ? 'active' : ''}`}
            aria-current={pathname.startsWith(href) ? 'page' : undefined}
          >
            <Icon />
            {label}
          </Link>
        ))}
        <div className="spacer" />
        <div className="whoami">
          <b>{user.display_name}</b>
          {user.email}
          <br />
          <span className="badge brand" style={{ marginTop: 6 }}>
            {user.role}
          </span>
        </div>
        <button
          type="button"
          className="btn secondary"
          onClick={() => {
            logout();
            router.replace('/login');
          }}
        >
          <LogOutIcon />
          Sign out
        </button>
        </nav>
      </aside>
      <main className="main">{children}</main>
    </div>
  );
}
