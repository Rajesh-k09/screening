import { useState, type FormEvent } from "react";
import { AlertCircle, Briefcase, Eye, EyeOff, Loader2, Lock, Sparkles } from "lucide-react";
import { api, setAuthToken } from "../api/client";

interface LoginScreenProps {
  initialNotice?: string | null;
  onSuccess: () => void;
}

export function LoginScreen({ initialNotice, onSuccess }: LoginScreenProps) {
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(initialNotice ?? null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!password || isSubmitting) return;

    setError(null);
    setIsSubmitting(true);
    try {
      const res = await api.login(password);
      setAuthToken(res.access_token);
      setPassword("");
      onSuccess();
    } catch (err) {
      const msg =
        err instanceof Error && err.message
          ? err.message
          : "Sign-in failed. Please check your access password.";
      setError(msg);
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-[#F5F7FC] px-4 py-10 text-[#263449]">
      <div className="w-full max-w-md rounded-2xl border border-[#E1E8F2] bg-white p-7 shadow-xl shadow-slate-900/5">
        <div className="brand-tile-gradient border border-[#DCE6F5] rounded-[15px] px-4 py-5 text-center mb-6">
          <div className="relative w-16 h-12 mx-auto mb-2.5 flex items-center justify-center rounded-2xl bg-gradient-to-br from-[#D6E5FC] to-[#E9E0FC]">
            <Briefcase className="w-6 h-6 text-[#29466F]" />
            <Sparkles className="w-3.5 h-3.5 text-[#8A75C8] absolute top-1.5 right-1.5" />
          </div>
          <h1 className="text-[#29466F] text-xl font-extrabold tracking-tight">
            Recruitment Suite
          </h1>
          <p className="text-[#64748B] text-xs mt-1">
            AI Screening &amp; Pipeline Analytics
          </p>
        </div>

        <div className="mb-5">
          <h2 className="text-base font-bold text-[#243B60]">
            Sign in to continue
          </h2>
          <p className="text-xs text-[#64748B] mt-1">
            Enter the shared workspace access password to view candidate screening,
            analytics, and the Recruitment Assistant.
          </p>
        </div>

        {error && (
          <div
            role="alert"
            className="mb-4 flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-[#DC2626]"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label
              htmlFor="access-password"
              className="mb-1.5 block text-xs font-semibold text-[#31527F]"
            >
              Access Password
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#64748B]" />
              <input
                id="access-password"
                type={showPassword ? "text" : "password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoFocus
                autoComplete="current-password"
                placeholder="Enter workspace password"
                disabled={isSubmitting}
                className="w-full rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] py-2.5 pl-9 pr-10 text-sm text-[#263449] placeholder-[#94A3B8] focus:border-[#2563EB] focus:bg-white focus:outline-none disabled:opacity-60"
              />
              <button
                type="button"
                onClick={() => setShowPassword((prev) => !prev)}
                aria-label={showPassword ? "Hide password" : "Show password"}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-1 text-[#64748B] hover:text-[#243B60]"
              >
                {showPassword ? (
                  <EyeOff className="h-4 w-4" />
                ) : (
                  <Eye className="h-4 w-4" />
                )}
              </button>
            </div>
          </div>

          <button
            type="submit"
            disabled={isSubmitting || !password}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#2563EB] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#1D4ED8] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/40 disabled:cursor-not-allowed disabled:opacity-55"
          >
            {isSubmitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Verifying...</span>
              </>
            ) : (
              <span>Sign In</span>
            )}
          </button>
        </form>

        <p className="mt-6 text-center text-[11px] text-[#94A3B8]">
          Protected by shared-password token authentication
        </p>
      </div>
    </div>
  );
}
