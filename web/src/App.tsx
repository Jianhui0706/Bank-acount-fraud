// 布局和路由：只有两个页面（计划书 2.2）
import { Layout, Menu } from "antd";
import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import ModelPerformance from "./pages/ModelPerformance";
import RiskAssessment from "./pages/RiskAssessment";

const PAGES = [
  { key: "/assessment", label: "顾客风险评估", element: <RiskAssessment /> },
  { key: "/performance", label: "模型效果展示", element: <ModelPerformance /> },
];

export default function App() {
  const navigate = useNavigate();
  const { pathname } = useLocation();

  return (
    <Layout style={{ minHeight: "100vh" }}>
      <Layout.Header style={{ display: "flex", alignItems: "center", gap: 32 }}>
        <div style={{ color: "#fff", fontSize: 18, fontWeight: 600, whiteSpace: "nowrap" }}>
          银行开户欺诈检测
        </div>
        <Menu
          theme="dark"
          mode="horizontal"
          selectedKeys={[pathname]}
          items={PAGES.map(({ key, label }) => ({ key, label }))}
          onClick={({ key }) => navigate(key)}
          style={{ flex: 1 }}
        />
      </Layout.Header>
      <Layout.Content style={{ padding: 24, maxWidth: 1400, width: "100%", margin: "0 auto" }}>
        <Routes>
          {PAGES.map(({ key, element }) => (
            <Route key={key} path={key} element={element} />
          ))}
          <Route path="*" element={<Navigate to="/assessment" replace />} />
        </Routes>
      </Layout.Content>
    </Layout>
  );
}
