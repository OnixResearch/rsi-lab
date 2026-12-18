//! Learned/rule decisions. Policies only rank supplied candidates; the runtime validates
//! and executes.

pub mod communication;
pub mod coordination;
pub mod decision;
pub mod growth;

pub use communication::{
    CommMode, CommPlan, CommunicationPolicy, PayloadMode, PlannedRequest, RequestKind,
};
pub use decision::{
    AgentView, CLAIM_KEY_PREFIX, ClaimsRule, CommTrace, Decision, DecisionPolicy, LearnedComm,
    SentPlan,
};
pub use swarm_model::CandidateAction;
