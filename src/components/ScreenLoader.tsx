interface ScreenLoaderProps {
  label: string;
  visible?: boolean;
}

export function ScreenLoader({ label, visible = true }: ScreenLoaderProps) {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-hidden={!visible}
      data-testid="screen-loader"
      data-visible={visible ? 'true' : 'false'}
      className={`fixed inset-0 z-40 flex flex-col items-center justify-center bg-[#0c0806] px-6 text-center transition-opacity ease-out ${
        visible
          ? 'opacity-100 duration-200 pointer-events-auto'
          : 'opacity-0 duration-500 pointer-events-none'
      }`}
    >
      <div className="w-11 h-11 rounded-full border-2 border-[#c89c54]/25 border-t-[#f6cb6b] animate-spin" />
      <p className="mt-4 font-display text-sm sm:text-base font-bold uppercase tracking-[0.22em] text-[#f2dfb9]">
        {label}
      </p>
    </div>
  );
}
