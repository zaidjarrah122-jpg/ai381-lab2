// loadtest/k6.js
// Adapted to this service's schema: the API expects monthly_fee (not monthly_charges)
// and the lowercase category values the model was trained on.
import http from "k6/http";
import { check, sleep } from "k6";

export const options = {
  stages: [
    { duration: "30s", target: 20 },
    { duration: "2m", target: 60 },
    { duration: "30s", target: 0 },
  ],
  thresholds: {
    http_req_failed: ["rate<0.01"],
    http_req_duration: ["p(95)<300"],
  },
};

const contracts = ["month-to-month", "one-year", "two-year"];
const services = ["dsl", "fiber", "none"];

export default function () {
  const body = JSON.stringify({
    tenure_months: Math.floor(Math.random() * 72),
    monthly_fee: 20 + Math.random() * 100,
    contract: contracts[Math.floor(Math.random() * 3)],
    internet_service: services[Math.floor(Math.random() * 3)],
    support_calls: Math.floor(Math.random() * 6),
  });
  const res = http.post(`${__ENV.URL}/predict`, body, { headers: { "Content-Type": "application/json" } });
  check(res, { "status is 200": (r) => r.status === 200 });
  sleep(0.1);
}
