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
