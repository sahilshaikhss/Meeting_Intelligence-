import { Navigate, Route, Routes } from "react-router-dom";
import HostPage from "./pages/HostPage";
import ChatPage from "./pages/ChatPage";

function App() {
  return <Routes>
    <Route path="/host" element={import.meta.env.VITE_AZURE_CHAT_ONLY === "1" ? <Navigate to="/chat" replace /> : <HostPage />} />
    <Route path="/chat" element={<ChatPage />} />
    <Route path="/" element={<Navigate to="/chat" replace />} />
    <Route path="*" element={<Navigate to="/chat" replace />} />
  </Routes>;
}

export default App;
