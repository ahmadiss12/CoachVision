import { AlertCircleIcon } from './Icons';

/** A problem the person should read: red border and icon, normal text colour so it stays easy to read. */
export function ErrorBox({ children, style, id }) {
  return (
    <div className="error-box" role="alert" style={style} id={id}>
      <AlertCircleIcon size={18} />
      <span>{children}</span>
    </div>
  );
}
