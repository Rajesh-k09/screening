import { useEffect, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Loader2 } from "lucide-react";
import {
  api,
  clearAuthToken,
  getAuthToken,
  onUnauthorized,
} from "./api/client";
import { ChatbotWidget } from "./components/ChatbotWidget";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { Layout } from "./components/Layout";
import { LoginScreen } from "./components/LoginScreen";
import { AnalyticsPage } from "./pages/AnalyticsPage";
import { ModelsPage } from "./pages/ModelsPage";
import { OverviewPage } from "./pages/OverviewPage";
import { ScreeningPage } from "./pages/ScreeningPage";
import { UploadPage } from "./pages/UploadPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

export function App() {
  const [authStatus, setAuthStatus] = useState<"checking" | "authenticated" | "unauthenticated">(
    () => (getAuthToken() ? "checking" : "unauthenticated")
  );
  const [authNotice, setAuthNotice] = useState<string | null>(null);

  useEffect(() => {
    onUnauthorized((msg) => {
      queryClient.clear();
      setAuthNotice(msg ?? "Session expired. Please sign in again.");
      setAuthStatus("unauthenticated");
    });
    return () => onUnauthorized(null);
  }, []);

  useEffect(() => {
    if (authStatus !== "checking") return;
    let cancelled = false;
    api
      .verifySession()
      .then(() => {
        if (!cancelled) setAuthStatus("authenticated");
      })
      .catch((err) => {
        clearAuthToken();
        if (!cancelled) {
          setAuthNotice(
            err instanceof Error ? err.message : "Session expired. Please sign in again."
          );
          setAuthStatus("unauthenticated");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [authStatus]);

  function handleLoginSuccess() {
    setAuthNotice(null);
    queryClient.clear();
    setAuthStatus("authenticated");
  }

  function handleLogout() {
    clearAuthToken();
    queryClient.clear();
    setAuthNotice(null);
    setAuthStatus("unauthenticated");
  }

  if (authStatus === "checking") {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center bg-[#F5F7FC] text-[#475569] gap-3">
        <Loader2 className="h-7 w-7 animate-spin text-[#2563EB]" />
        <p className="text-sm font-medium">Verifying workspace session...</p>
      </div>
    );
  }

  if (authStatus === "unauthenticated") {
    return <LoginScreen initialNotice={authNotice} onSuccess={handleLoginSuccess} />;
  }

  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <ErrorBoundary>
          <Layout onLogout={handleLogout}>
            <Routes>
              <Route path="/" element={<OverviewPage />} />
              <Route path="/screening" element={<ScreeningPage />} />
              <Route path="/upload" element={<UploadPage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/models" element={<ModelsPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Layout>
          <ChatbotWidget />
        </ErrorBoundary>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;
