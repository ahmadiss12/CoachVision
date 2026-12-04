const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export function validateEmailInput(email) {
  const value = String(email ?? '').trim();
  if (!value) {
    return 'Email is required.';
  }
  if (!EMAIL_PATTERN.test(value)) {
    return 'Enter a valid email address.';
  }
  return null;
}

export function validatePasswordInput(password) {
  const value = String(password ?? '');
  if (!value) {
    return 'Password is required.';
  }
  if (value.length < 6) {
    return 'Password must be at least 6 characters.';
  }
  return null;
}

export function validateLoginFields({ email, password }) {
  return validateEmailInput(email) || validatePasswordInput(password);
}

export function validateRegisterFields({ email, password, confirmPassword }) {
  return (
    validateEmailInput(email)
    || validatePasswordInput(password)
    || (password !== confirmPassword ? 'Passwords do not match.' : null)
  );
}

export function validateNewPasswordFields({ currentPassword, newPassword, confirmPassword }) {
  if (currentPassword !== undefined && !currentPassword) {
    return 'Enter your current password.';
  }
  const passwordError = validatePasswordInput(newPassword);
  if (passwordError) {
    return passwordError.replace('Password', 'New password');
  }
  if (newPassword !== confirmPassword) {
    return 'New passwords do not match.';
  }
  if (currentPassword !== undefined && newPassword === currentPassword) {
    return 'Choose a new password that is different from your current one.';
  }
  return null;
}

export function validateResetCode(code) {
  return /^\d{6}$/.test(String(code ?? '').trim()) ? null : 'Enter the 6-digit code from the email.';
}

// ---------------------------------------------------------------------------
// Per-field checks. Each get*Errors function returns an object with one
// message per field that has a problem (an empty object when all is well), so
// a form can show every problem at once, each under its own field.

export const DISPLAY_NAME_MAX = 80;

export function validateDisplayNameInput(name) {
  const value = String(name ?? '').trim();
  if (!value) {
    return 'Enter your name.';
  }
  if (value.length > DISPLAY_NAME_MAX) {
    return `Keep your name to ${DISPLAY_NAME_MAX} characters or fewer.`;
  }
  return null;
}

function compact(errors) {
  return Object.fromEntries(Object.entries(errors).filter(([, message]) => Boolean(message)));
}

/** Sign in only checks that a password was typed: the server decides if it is right. */
export function getLoginErrors({ email, password }) {
  return compact({
    email: validateEmailInput(email),
    password: password ? null : 'Enter your password.',
  });
}

export function getRegisterErrors({ name, email, password, confirmPassword }) {
  let confirm = null;
  if (!confirmPassword) {
    confirm = 'Type your password again.';
  } else if (password !== confirmPassword) {
    confirm = 'Passwords do not match.';
  }
  return compact({
    name: name === undefined ? null : validateDisplayNameInput(name),
    email: validateEmailInput(email),
    password: validatePasswordInput(password),
    confirmPassword: confirm,
  });
}

/**
 * Shown while typing: a mismatch only counts once the confirmation is as long
 * as the password, so people are not told off halfway through typing it.
 */
export function getLiveConfirmError(password, confirmPassword) {
  if (!password || !confirmPassword || confirmPassword.length < password.length) {
    return null;
  }
  return password === confirmPassword ? null : 'Passwords do not match.';
}

/** Change password (with currentPassword) or reset password (without it). */
export function getNewPasswordErrors({ currentPassword, newPassword, confirmPassword }) {
  const errors = {};
  if (currentPassword !== undefined && !currentPassword) {
    errors.currentPassword = 'Enter your current password.';
  }
  const passwordError = validatePasswordInput(newPassword);
  if (passwordError) {
    errors.newPassword = passwordError.replace('Password', 'New password');
  } else if (currentPassword && newPassword === currentPassword) {
    errors.newPassword = 'Choose a new password that is different from your current one.';
  }
  if (!confirmPassword) {
    errors.confirmPassword = 'Type the new password again.';
  } else if (newPassword !== confirmPassword) {
    errors.confirmPassword = 'New passwords do not match.';
  }
  return errors;
}

export function getForgotEmailErrors({ email }) {
  return compact({ email: validateEmailInput(email) });
}

export function getResetErrors({ code, newPassword, confirmPassword }) {
  return compact({
    code: validateResetCode(code),
    ...getNewPasswordErrors({ newPassword, confirmPassword }),
  });
}

/** "Fix the 2 highlighted fields to continue." (null when nothing is wrong). */
export function describeFieldErrors(errors) {
  const count = Object.keys(errors ?? {}).length;
  if (count === 0) {
    return null;
  }
  return count === 1
    ? 'Fix the 1 highlighted field to continue.'
    : `Fix the ${count} highlighted fields to continue.`;
}

/** Drop one field's message, e.g. when the person edits that field. */
export function withoutFieldError(errors, field) {
  if (!errors?.[field]) {
    return errors;
  }
  const next = { ...errors };
  delete next[field];
  return next;
}
