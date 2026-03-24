// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

contract AuditLog {
    // Structure for audit events
    struct AuditEvent {
        string eventType;
        bytes32 dataHash;
        uint256 timestamp;
        address requester;
        bool verified;
    }

    // Structure for model registration
    struct ModelRegistry {
        bytes32 modelHash;
        uint256 accuracy;
        string dataset;
        uint256 registrationTime;
        address registeredBy;
    }

    // Mapping to store audit events
    mapping(uint256 => AuditEvent) public auditEvents;
    mapping(bytes32 => ModelRegistry) public modelRegistry;
    mapping(address => bool) public authorizedServices;

    // Counter for audit events
    uint256 public auditEventCount;

    // Owner of the contract
    address public owner;

    // Events
    event EventLogged(
        uint256 indexed eventId,
        string eventType,
        bytes32 dataHash,
        uint256 timestamp,
        address requester
    );

    event ModelRegistered(
        bytes32 indexed modelHash,
        uint256 accuracy,
        string dataset,
        uint256 registrationTime,
        address registeredBy
    );

    event ServiceAuthorized(address indexed service);
    event ServiceRevoked(address indexed service);
    event EventVerified(uint256 indexed eventId, bool verified);

    // Modifiers
    modifier onlyOwner() {
        require(msg.sender == owner, "Only owner can call this function");
        _;
    }

    modifier onlyAuthorized() {
        require(
            authorizedServices[msg.sender] || msg.sender == owner,
            "Only authorized services can call this function"
        );
        _;
    }

    // Constructor
    constructor() {
        owner = msg.sender;
        auditEventCount = 0;
        authorizedServices[msg.sender] = true;
    }

    // Function to log an event
    function logEvent(
        string memory _eventType,
        bytes32 _dataHash
    ) public onlyAuthorized returns (uint256) {
        uint256 eventId = auditEventCount++;

        auditEvents[eventId] = AuditEvent({
            eventType: _eventType,
            dataHash: _dataHash,
            timestamp: block.timestamp,
            requester: msg.sender,
            verified: false
        });

        emit EventLogged(eventId, _eventType, _dataHash, block.timestamp, msg.sender);

        return eventId;
    }

    // Function to register a model
    function registerModel(
        bytes32 _modelHash,
        uint256 _accuracy,
        string memory _dataset
    ) public onlyAuthorized returns (bytes32) {
        require(_accuracy > 0 && _accuracy <= 100, "Accuracy must be between 0 and 100");
        require(_modelHash != bytes32(0), "Model hash cannot be zero");

        modelRegistry[_modelHash] = ModelRegistry({
            modelHash: _modelHash,
            accuracy: _accuracy,
            dataset: _dataset,
            registrationTime: block.timestamp,
            registeredBy: msg.sender
        });

        emit ModelRegistered(_modelHash, _accuracy, _dataset, block.timestamp, msg.sender);

        return _modelHash;
    }

    // Function to verify an audit event
    function verifyEvent(uint256 _eventId) public onlyOwner {
        require(_eventId < auditEventCount, "Event ID does not exist");
        auditEvents[_eventId].verified = true;
        emit EventVerified(_eventId, true);
    }

    // Function to get audit event details
    function getAuditEvent(uint256 _eventId)
        public
        view
        returns (
            string memory eventType,
            bytes32 dataHash,
            uint256 timestamp,
            address requester,
            bool verified
        )
    {
        require(_eventId < auditEventCount, "Event ID does not exist");
        AuditEvent storage ae = auditEvents[_eventId];
        return (ae.eventType, ae.dataHash, ae.timestamp, ae.requester, ae.verified);
    }

    // Function to get model registry details
    function getModelRegistry(bytes32 _modelHash)
        public
        view
        returns (
            bytes32 modelHash,
            uint256 accuracy,
            string memory dataset,
            uint256 registrationTime,
            address registeredBy
        )
    {
        ModelRegistry storage mr = modelRegistry[_modelHash];
        return (mr.modelHash, mr.accuracy, mr.dataset, mr.registrationTime, mr.registeredBy);
    }

    // Function to authorize a service
    function authorizeService(address _service) public onlyOwner {
        require(_service != address(0), "Service address cannot be zero");
        authorizedServices[_service] = true;
        emit ServiceAuthorized(_service);
    }

    // Function to revoke service authorization
    function revokeService(address _service) public onlyOwner {
        authorizedServices[_service] = false;
        emit ServiceRevoked(_service);
    }

    // Function to verify chain integrity (simple verification)
    function verifyChain(uint256 _eventId, bytes32 _expectedHash) public view returns (bool) {
        require(_eventId < auditEventCount, "Event ID does not exist");
        return auditEvents[_eventId].dataHash == _expectedHash;
    }

    // Function to get total audit events count
    function getEventCount() public view returns (uint256) {
        return auditEventCount;
    }
}
