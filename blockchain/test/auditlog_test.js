const AuditLog = artifacts.require("AuditLog");

contract("AuditLog", (accounts) => {
  let auditLog;
  const owner = accounts[0];
  const service1 = accounts[1];
  const service2 = accounts[2];

  beforeEach(async () => {
    auditLog = await AuditLog.new({ from: owner });
  });

  describe("Initialization", () => {
    it("should set the owner correctly", async () => {
      const contractOwner = await auditLog.owner();
      assert.equal(contractOwner, owner, "Owner should be the deployer");
    });

    it("should initialize audit event count to 0", async () => {
      const count = await auditLog.getEventCount();
      assert.equal(count.toNumber(), 0, "Initial event count should be 0");
    });

    it("should authorize owner as a service by default", async () => {
      const isAuthorized = await auditLog.authorizedServices(owner);
      assert.equal(isAuthorized, true, "Owner should be authorized");
    });
  });

  describe("Service Authorization", () => {
    it("should allow owner to authorize a service", async () => {
      await auditLog.authorizeService(service1, { from: owner });
      const isAuthorized = await auditLog.authorizedServices(service1);
      assert.equal(isAuthorized, true, "Service should be authorized");
    });

    it("should not allow non-owner to authorize a service", async () => {
      try {
        await auditLog.authorizeService(service2, { from: service1 });
        assert.fail("Should have thrown an error");
      } catch (error) {
        assert.include(
          error.message,
          "Only owner can call this function",
          "Non-owner should not be able to authorize"
        );
      }
    });

    it("should allow owner to revoke service authorization", async () => {
      await auditLog.authorizeService(service1, { from: owner });
      await auditLog.revokeService(service1, { from: owner });
      const isAuthorized = await auditLog.authorizedServices(service1);
      assert.equal(isAuthorized, false, "Service should be revoked");
    });
  });

  describe("Event Logging", () => {
    it("should allow authorized service to log an event", async () => {
      await auditLog.authorizeService(service1, { from: owner });

      const dataHash = web3.utils.keccak256("test data");
      const tx = await auditLog.logEvent("TestEvent", dataHash, { from: service1 });

      assert.ok(tx.receipt.status, "Transaction should be successful");

      const event = await auditLog.getAuditEvent(0);
      assert.equal(event.eventType, "TestEvent", "Event type should match");
      assert.equal(event.dataHash, dataHash, "Data hash should match");
      assert.equal(event.requester, service1, "Requester should be service1");
      assert.equal(event.verified, false, "Event should not be verified initially");
    });

    it("should not allow unauthorized service to log an event", async () => {
      const dataHash = web3.utils.keccak256("test data");

      try {
        await auditLog.logEvent("TestEvent", dataHash, { from: service2 });
        assert.fail("Should have thrown an error");
      } catch (error) {
        assert.include(
          error.message,
          "Only authorized services can call this function",
          "Unauthorized service should not be able to log"
        );
      }
    });

    it("should increment event count when logging events", async () => {
      const dataHash = web3.utils.keccak256("test data");

      await auditLog.logEvent("Event1", dataHash, { from: owner });
      let count = await auditLog.getEventCount();
      assert.equal(count.toNumber(), 1, "Event count should be 1");

      await auditLog.logEvent("Event2", dataHash, { from: owner });
      count = await auditLog.getEventCount();
      assert.equal(count.toNumber(), 2, "Event count should be 2");
    });
  });

  describe("Model Registration", () => {
    it("should allow authorized service to register a model", async () => {
      await auditLog.authorizeService(service1, { from: owner });

      const modelHash = web3.utils.keccak256("model data");
      const accuracy = 95;
      const dataset = "training_data_v1";

      const tx = await auditLog.registerModel(modelHash, accuracy, dataset, { from: service1 });
      assert.ok(tx.receipt.status, "Transaction should be successful");

      const model = await auditLog.getModelRegistry(modelHash);
      assert.equal(model.accuracy, accuracy, "Accuracy should match");
      assert.equal(model.dataset, dataset, "Dataset should match");
      assert.equal(model.registeredBy, service1, "Registered by should be service1");
    });

    it("should not allow accuracy outside valid range", async () => {
      const modelHash = web3.utils.keccak256("model data");

      try {
        await auditLog.registerModel(modelHash, 101, "dataset", { from: owner });
        assert.fail("Should have thrown an error");
      } catch (error) {
        assert.include(
          error.message,
          "Accuracy must be between 0 and 100",
          "Accuracy validation should fail"
        );
      }
    });

    it("should not allow zero model hash", async () => {
      try {
        await auditLog.registerModel(
          "0x0000000000000000000000000000000000000000000000000000000000000000",
          95,
          "dataset",
          { from: owner }
        );
        assert.fail("Should have thrown an error");
      } catch (error) {
        assert.include(
          error.message,
          "Model hash cannot be zero",
          "Zero model hash should be rejected"
        );
      }
    });

    it("should not allow unauthorized service to register a model", async () => {
      const modelHash = web3.utils.keccak256("model data");

      try {
        await auditLog.registerModel(modelHash, 95, "dataset", { from: service2 });
        assert.fail("Should have thrown an error");
      } catch (error) {
        assert.include(
          error.message,
          "Only authorized services can call this function",
          "Unauthorized service should not be able to register"
        );
      }
    });
  });

  describe("Event Verification", () => {
    it("should allow owner to verify an event", async () => {
      const dataHash = web3.utils.keccak256("test data");
      await auditLog.logEvent("TestEvent", dataHash, { from: owner });

      const eventBefore = await auditLog.getAuditEvent(0);
      assert.equal(eventBefore.verified, false, "Event should not be verified initially");

      await auditLog.verifyEvent(0, { from: owner });

      const eventAfter = await auditLog.getAuditEvent(0);
      assert.equal(eventAfter.verified, true, "Event should be verified");
    });

    it("should not allow non-owner to verify an event", async () => {
      const dataHash = web3.utils.keccak256("test data");
      await auditLog.logEvent("TestEvent", dataHash, { from: owner });

      try {
        await auditLog.verifyEvent(0, { from: service1 });
        assert.fail("Should have thrown an error");
      } catch (error) {
        assert.include(
          error.message,
          "Only owner can call this function",
          "Non-owner should not be able to verify"
        );
      }
    });
  });

  describe("Chain Verification", () => {
    it("should verify chain integrity when hash matches", async () => {
      const dataHash = web3.utils.keccak256("test data");
      await auditLog.logEvent("TestEvent", dataHash, { from: owner });

      const isValid = await auditLog.verifyChain(0, dataHash);
      assert.equal(isValid, true, "Chain verification should return true");
    });

    it("should fail chain verification when hash does not match", async () => {
      const dataHash = web3.utils.keccak256("test data");
      const wrongHash = web3.utils.keccak256("wrong data");

      await auditLog.logEvent("TestEvent", dataHash, { from: owner });

      const isValid = await auditLog.verifyChain(0, wrongHash);
      assert.equal(isValid, false, "Chain verification should return false");
    });
  });
});
