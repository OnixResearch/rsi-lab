//! Scenario::validate and HierParams::check, rule by rule. Every scenario an episode or arm runs
//! passes these first, so each rule is asserted by its own message on an otherwise valid
//! scenario: a rule that stopped firing would let a malformed workload run.

use swarm_core::protocol::{Actor, ValueRule};
use swarm_core::scenario::{
    Action, HierParams, Scenario, ScenarioEvent, ScenarioFact, Trigger, cooperative_with,
};

/// Valid: agents a0..a2 own shards s0..s2; t1 (assigned to a0) has the codename fact, whose
/// value rule the orbit_altitude and fuel_type facts need; t2 is assigned to a1.
fn base() -> Scenario {
    let s = cooperative_with(3, 42, true);
    s.validate().unwrap();
    s
}

/// `edit` breaks one rule of a valid scenario; validation must refuse it, naming `rule`.
#[track_caller]
fn refused(rule: &str, edit: impl FnOnce(&mut Scenario)) {
    let mut s = base();
    edit(&mut s);
    let err = format!("{:#}", s.validate().expect_err(rule));
    assert!(err.contains(rule), "{err:?} does not name {rule:?}");
}

#[track_caller]
fn accepted(edit: impl FnOnce(&mut Scenario)) {
    let mut s = base();
    edit(&mut s);
    s.validate().unwrap();
}

fn at_start(action: Action) -> impl FnOnce(&mut Scenario) {
    move |s| {
        s.events.push(ScenarioEvent {
            trigger: Trigger::Start,
            action,
        })
    }
}

#[test]
fn the_format_and_version_are_exact() {
    refused("format must be", |s| s.format.push('x'));
    refused("unsupported scenario version", |s| s.version += 1);
}

#[test]
fn ids_of_every_kind_are_1_to_48_bytes_without_a_slash() {
    let extra_doc = |id: String| {
        move |s: &mut Scenario| {
            let mut d = s.shards[0].documents[0].clone();
            d.id = id;
            s.shards[0].documents.push(d);
        }
    };
    accepted(extra_doc("d".repeat(48)));
    refused("document id", extra_doc("d".repeat(49)));
    refused("agent id", |s| s.agents[0].id.clear());
    refused("shard id", |s| s.shards[0].id = "s/0".into());
    refused("task id", |s| s.tasks[1].id = "t/2".into());
    refused("fact id", |s| s.tasks[1].facts[0].key.clear());
}

#[test]
fn agents_are_unique_and_report_only_to_known_coordinators() {
    refused("duplicate agent a0", |s| {
        let a = s.agents[0].clone();
        s.agents.push(a);
    });
    refused("scenario has no agents", |s| s.agents.clear());
    refused("agent a1 supervisor nobody unknown", |s| {
        s.agents[1].supervisor = Some("nobody".into())
    });
    refused("agent a1 reports to a0, which is not a coordinator", |s| {
        s.agents[1].supervisor = Some("a0".into())
    });
    accepted(|s| {
        s.agents[0].actor = Actor::Coordinator;
        s.agents[1].supervisor = Some("a0".into());
    });
}

#[test]
fn supervision_never_cycles() {
    refused("supervisor cycle through", |s| {
        for a in &mut s.agents[..2] {
            a.actor = Actor::Coordinator;
        }
        s.agents[0].supervisor = Some("a1".into());
        s.agents[1].supervisor = Some("a0".into());
    });
}

#[test]
fn shards_and_documents_are_unique_and_held_by_the_agent_that_owns_them() {
    refused("shard s0 owner nobody unknown", |s| {
        s.shards[0].owner = "nobody".into()
    });
    refused("duplicate document brief in s0", |s| {
        let d = s.shards[0].documents[0].clone();
        s.shards[0].documents.push(d);
    });
    refused("duplicate shard s0", |s| {
        let shard = s.shards[0].clone();
        s.shards.push(shard);
    });
    refused("agent a0 shard nowhere unknown", |s| {
        s.agents[0].shard = Some("nowhere".into())
    });
    refused("agent a0 claims shard s1 owned by a1", |s| {
        s.agents[0].shard = Some("s1".into())
    });
}

#[test]
fn tasks_are_unique_and_assigned_to_known_agents() {
    refused("duplicate task t2", |s| {
        let t = s.tasks[1].clone();
        s.tasks.push(t);
    });
    refused("task t2 assignee unknown", |s| {
        s.tasks[1].assignee = "nobody".into()
    });
}

#[test]
fn a_task_names_each_fact_once_in_its_template_and_asks_at_least_one_source() {
    refused("task t2 has no facts", |s| s.tasks[1].facts.clear());
    refused("duplicate fact mission_codename in t1", |s| {
        let f = s.tasks[0].facts[0].clone();
        s.tasks[0].facts.push(f);
    });
    refused("fact launch_window max_sources must be >= 1", |s| {
        s.tasks[1].facts[0].max_sources = 0
    });
    refused("task t1 template lacks {fuel_type}", |s| {
        s.tasks[0].answer_template = "Brief: {mission_codename} | {orbit_altitude}".into()
    });
    refused("task t2 expects unknown fact ghost", |s| {
        s.tasks[1].expected.insert("ghost".into(), "x".into());
    });
}

#[test]
fn needs_name_known_facts_with_value_rules_exactly_once_in_the_query() {
    let rule = "fact mission_codename value rule needs non-empty `after` and `before`";
    refused(rule, |s| {
        s.tasks[0].facts[0].value.as_mut().unwrap().after.clear()
    });
    refused(rule, |s| {
        s.tasks[0].facts[0].value.as_mut().unwrap().before.clear()
    });
    refused("fact orbit_altitude lists a need twice", |s| {
        s.tasks[0].facts[1].needs.push("mission_codename".into())
    });
    refused(
        "fact orbit_altitude query placeholders must be exactly its needs",
        |s| s.tasks[0].facts[1].query = "orbit altitude".into(),
    );
    refused("fact orbit_altitude needs unknown fact ghost in t1", |s| {
        let f = &mut s.tasks[0].facts[1];
        f.needs = vec!["ghost".into()];
        f.query = "orbit altitude {ghost}".into();
    });
    refused(
        "fact mission_codename is needed by orbit_altitude but has no value rule",
        |s| s.tasks[0].facts[0].value = None,
    );
}

#[test]
fn needs_never_cycle() {
    refused("cyclic fact needs through", |s| {
        let facts = &mut s.tasks[0].facts;
        facts[0].needs = vec!["orbit_altitude".into()];
        facts[0].query = "codename {orbit_altitude}".into();
        facts[1].value = Some(ValueRule {
            after: "is ".into(),
            before: " km".into(),
        });
    });
}

#[test]
fn events_name_known_agents_tasks_shards_and_documents() {
    let assign = |task: &str| Action::AssignTask { task: task.into() };
    let update_doc = |shard: &str, doc: &str| Action::UpdateDocument {
        shard: shard.into(),
        doc: doc.into(),
        text: "revised".into(),
    };
    let cancel = |agent: &str, task: &str| Action::CancelTask {
        agent: agent.into(),
        task: task.into(),
    };
    accepted(at_start(assign("t2")));
    accepted(at_start(update_doc("s0", "brief")));
    accepted(at_start(cancel("a1", "t2")));
    refused("trigger agent nobody unknown", |s| {
        s.events.push(ScenarioEvent {
            trigger: Trigger::TaskCompleted {
                agent: "nobody".into(),
                task: "t2".into(),
            },
            action: assign("t2"),
        })
    });
    refused(
        "event shard nowhere unknown",
        at_start(update_doc("nowhere", "brief")),
    );
    refused(
        "event doc nothing unknown in s0",
        at_start(update_doc("s0", "nothing")),
    );
    refused(
        "event agent nobody unknown",
        at_start(cancel("nobody", "t2")),
    );
    refused(
        "event task nothing unknown",
        at_start(cancel("a1", "nothing")),
    );
    refused("event task nothing unknown", at_start(assign("nothing")));
}

#[test]
fn a_task_update_asks_a_question_and_leaves_a_valid_task() {
    let update =
        |task: &str, question: &str, facts: Option<Vec<ScenarioFact>>| Action::UpdateTask {
            task: task.into(),
            question: question.into(),
            facts,
            answer_template: None,
            expected: None,
        };
    accepted(at_start(update("t2", "When does it open now?", None)));
    refused(
        "event task nothing unknown",
        at_start(update("nothing", "Why?", None)),
    );
    refused(
        "update of t2 has an empty question",
        at_start(update("t2", "", None)),
    );
    refused(
        "update_task t2: task t2 has no facts",
        at_start(update("t2", "When does it open now?", Some(vec![]))),
    );
}

#[test]
fn hierarchy_parameters_stay_in_range() {
    let p = |workers, depth, fanout, replicas| HierParams {
        workers,
        depth,
        fanout,
        replicas,
        dependent: false,
    };
    let refused = |p: HierParams, rule: &str| {
        let err = p.check().expect_err(rule).to_string();
        assert!(err.contains(rule), "{err:?} does not name {rule:?}");
    };
    for ok in [p(2, 1, 1, 1), p(64, 1, 1, 1), p(8, 3, 1, 1), p(8, 1, 1, 8)] {
        ok.check().unwrap();
    }
    refused(p(1, 1, 1, 1), "workers must be 2..=64");
    refused(p(65, 1, 1, 1), "workers must be 2..=64");
    refused(p(8, 0, 1, 1), "depth must be 1..=3");
    refused(p(8, 4, 1, 1), "depth must be 1..=3");
    refused(p(8, 1, 0, 1), "fanout must be >= 1");
    refused(p(8, 1, 1, 0), "replicas must be 1..=workers");
    refused(p(8, 1, 1, 9), "replicas must be 1..=workers");
    // depth 2, fanout 4: four leaf coordinators, each needing its own holding group
    p(8, 2, 4, 2).check().unwrap();
    refused(
        p(8, 2, 4, 4),
        "4 leaf coordinators but only 2 holding groups",
    );
}
