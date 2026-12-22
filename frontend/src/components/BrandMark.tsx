export function BrandMark({ size = 30 }: { size?: number }) {
  return (
    <span className="brand-mark" style={{ width: size, height: size }} aria-hidden="true">
      <svg width={size * 0.62} height={size * 0.62} viewBox="0 0 24 24" fill="none">
        <path d="M4 17c0-7 5-11 15-11-1 8-5 12-11 12" stroke="#9FD3AE" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M4 19l7-7" stroke="#9FD3AE" strokeWidth="2" strokeLinecap="round" />
      </svg>
    </span>
  );
}
