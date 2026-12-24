import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from azure.core.exceptions import ClientAuthenticationError, HttpResponseError
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from app import main
from app.agents.azure_deployment import AzureDeployment, DeploymentConnectionError, DeploymentIdentity
from app.agents.migration_orchestrator import MigrationOrchestratorService
from app.config import Settings
from app.schemas.chat import MigrationPhase


class AzureTargetChatTest(unittest.TestCase):
    def test_proxy_error_does_not_suggest_changing_credentials(self):
        identity = DeploymentIdentity.create(*(str(uuid4()) for _ in range(3)), "synthetic-secret")
        credential = Mock()
        credential.__enter__ = Mock(return_value=credential)
        credential.__exit__ = Mock(return_value=None)
        credential.get_token.side_effect = ClientAuthenticationError("Unable to connect to proxy")
        with patch.object(DeploymentIdentity, "credential", return_value=credential):
            with self.assertRaisesRegex(DeploymentConnectionError, "could not reach Azure sign-in"):
                AzureDeployment.check_identity(identity)

    def test_client_and_server_deployments_stay_isolated(self):
        db = Path("var").resolve() / f"test-deployment-{uuid4().hex}.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        test_secret = "isolated-client-secret-value"
        tenant, app_id, client_sub = (str(uuid4()) for _ in range(3))
        host_tenant, host_app, host_sub = (str(uuid4()) for _ in range(3))
        settings = Settings(_env_file=None, sqlite_path=str(db), app_env="development",
                            azure_target_credential_key=Fernet.generate_key().decode(),
                            azure_tenant_id=host_tenant, azure_client_id=host_app,
                            azure_client_secret="server-test-secret", azure_subscription_id=host_sub)
        scope_checks = []
        deny = {client_sub}
        scoped_group = "rg-internal-lab-AI-Delta"
        fake_model = Mock()
        def group_get(group):
            sid = scope_checks[-1][0]
            if sid in deny:
                exc = HttpResponseError("Blocked")
                exc.status_code = 403
                raise exc
            return Mock(name=group)
        def cloud_client(identity):
            scope_checks.append((identity.subscription_id, identity.client_id))
            client = Mock()
            client.__enter__ = Mock(return_value=client)
            client.__exit__ = Mock(return_value=None)
            client.resource_groups.get.side_effect = group_get
            return client

        try:
            with patch.object(main, "get_settings", return_value=settings), \
                 patch("app.agents.migration_orchestrator.build_runtime_chat_model", return_value=fake_model), \
                 patch.object(MigrationOrchestratorService, "_init_mcp"), \
                 patch.object(AzureDeployment, "check_identity") as auth, \
                 patch.object(AzureDeployment, "resource_client", side_effect=cloud_client):
                app = main.create_app()
                with TestClient(app, client=("127.0.0.1", 55123)) as http:
                    repo = app.state.session_repository
                    orchestrator = app.state.migration_orchestrator
                    browser_a = {"X-Migration-Session-Key": "a" * 64}
                    browser_b = {"X-Migration-Session-Key": "b" * 64}
                    def new(owner, phase=MigrationPhase.CLOUD_SELECTED, data=None):
                        res = http.post("/v1/chat/sessions", headers=owner)
                        assert res.status_code == 201, res.text
                        sid = res.json()["session_id"]
                        repo.update_phase(sid, phase, phase_data_patch={"cloud_region": "centralus", "source_system": "sap_s4", **(data or {})},
                                          source_system="sap_s4", cloud_provider="azure")
                        return sid
                    def say(sid, owner, message="", **extra):
                        result = http.post(f"/v1/chat/{sid}/message", headers=owner, json={"message": message, **extra})
                        assert result.status_code == 200, result.text
                        return result.json()
                    def approval(response):
                        assert len(response["pending_approvals"]) == 1, response
                        return response["pending_approvals"][0]
                    form = {"tenant_id": tenant, "client_id": app_id, "client_secret": test_secret,
                            "subscription_id": client_sub, "resource_group": scoped_group}
                    sid = new(browser_a)
                    assert not say(sid, browser_a, "Proceed with account setup")["phase_data"].get("azure_target")
                    assert not auth.called and not scope_checks
                    assert say(sid, browser_a, "Connect client Azure")["input_request"] == "azure_target"
                    pasted = say(sid, browser_a, "client_secret: " + test_secret)
                    assert pasted["input_request"] == "azure_target"
                    result = say(sid, browser_a, azure_target=form)
                    assert result["status"] == "error", result
                    assert "denied resource-group read" in result["message"], result
                    assert result["migration_phase"] == "AZURE_AUTHENTICATED", result
                    assert not result["pending_approvals"] and scope_checks == [(client_sub, app_id)], result
                    assert result["phase_data"]["azure_target"]["subscription_id"] == client_sub
                    stored = repo.get_session(sid)["phase_data"]
                    assert stored["azure_target_secret"] and test_secret not in json.dumps(stored)
                    assert test_secret == orchestrator._deployment_identity(sid).client_secret
                    assert "azure_target_secret" not in json.dumps(result) and test_secret not in json.dumps(result)
                    assert not say(sid, browser_a, "Retry")["pending_approvals"]
                    deny.clear()
                    plan = approval(say(sid, browser_a, "Retry"))
                    assert plan["tool_args"]["subscription_id"] == client_sub, plan
                    assert plan["tool_args"]["mode"] == "existing" and plan["tool_args"]["resource_group"] == scoped_group
                    assert http.get(f"/v1/chat/{sid}/status", headers=browser_b).status_code == 404
                    assert http.post(f"/v1/chat/{sid}/message", headers=browser_b, json={"message": "approve", "approval_id": plan["approval_id"], "approve": True}).status_code == 404
                    assert not http.get("/v1/chat/sessions", headers=browser_b).json()["sessions"]

                    # Reconnecting invalidates approvals even when the new credentials target the same scope.
                    again = say(sid, browser_a, azure_target=form)
                    assert again["status"] == "ok", again
                    assert say(sid, browser_a, approval_id=plan["approval_id"], approve=True)["status"] == "error"
                    fresh = approval(say(sid, browser_a, "Review resource group"))
                    verified = say(sid, browser_a, approval_id=fresh["approval_id"], approve=True)
                    assert "existing Key Vault" in verified["message"], verified
                    assert verified["phase_data"]["vault_config"]["resource_group_ready"]
                    switched = say(sid, browser_a, azure_target={**form, "subscription_id": host_sub})
                    assert switched["status"] == "error" and "Start a new migration" in switched["message"], switched
                    assert orchestrator._get_azure_subscription_id(sid) == client_sub

                    test_sid = new(browser_b, MigrationPhase.AZURE_AUTHENTICATED,
                                   {"resource_choices": {"resource_group": {"mode": "existing", "name": scoped_group}}})
                    verified_test = say(test_sid, browser_b, "Use server Azure for test")
                    assert verified_test["status"] == "ok", verified_test
                    assert verified_test["phase_data"]["azure_target"]["subscription_id"] == host_sub, verified_test
                    assert scope_checks[-1] == (host_sub, host_app)
                    test_plan = approval(say(test_sid, browser_b, "Review resource group"))
                    assert test_plan["tool_args"]["subscription_id"] == host_sub
                    assert orchestrator._get_azure_subscription_id(sid) == client_sub

                    malformed = http.post(f"/v1/chat/{sid}/message", headers=browser_a,
                                          json={"azure_target": {**form, "client_secret": [test_secret]}})
                    assert malformed.status_code == 422 and test_secret not in malformed.text, malformed.text
                    history = http.get(f"/v1/chat/{sid}/history", headers=browser_a).text
                    assert test_secret not in history and not fake_model.invoke.called
                    assert not AzureDeployment(Settings(_env_file=None, app_env="production")).allow_server_connection

        finally:
            db.unlink(missing_ok=True)
