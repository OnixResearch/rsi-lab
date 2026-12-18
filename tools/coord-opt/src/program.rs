//! The coordination program: `Predict<Coordinate>`, situation -> action letter (`A` = candidate 0).
//! Its instruction starts as `djev::DECISION_INSTRUCTIONS`, so the zero-shot program sends exactly the
//! `djev-choice-v1` request.

use anyhow::{Result, anyhow};
use dspy_rs::{Demo, Module, ModuleState, Predict, PredictError, Predicted, Schema, Signature};
use serde_json::Value;

use crate::djev::{self, Template};

/// A candidate letter: `A` is candidate 0 of the situation's `Candidates:` list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[Schema]
pub enum Letter {
    A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
}

impl Letter {
    pub const ALL: [Letter; 26] = [
        Letter::A, Letter::B, Letter::C, Letter::D, Letter::E, Letter::F, Letter::G, Letter::H, Letter::I,
        Letter::J, Letter::K, Letter::L, Letter::M, Letter::N, Letter::O, Letter::P, Letter::Q, Letter::R,
        Letter::S, Letter::T, Letter::U, Letter::V, Letter::W, Letter::X, Letter::Y, Letter::Z,
    ];

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|l| *l == self).expect("every letter is listed")
    }

    pub fn from_index(i: usize) -> Result<Self> {
        Self::ALL.get(i).copied().ok_or_else(|| anyhow!("candidate index {i} has no letter"))
    }
}

/// Which one of these candidate actions should the agent take next, given its task, status facts, evidence, peers, pending requests and recent events?
#[derive(Signature, Clone, Debug)]
pub struct Coordinate {
    #[input]
    pub situation: String,

    #[output]
    pub action: Letter,
}

#[derive(facet::Facet)]
#[facet(crate = facet)]
pub struct CoordProgram {
    pub predictor: Predict<Coordinate>,
}

dspy_rs::predictors!(CoordProgram { predictor });

impl Default for CoordProgram {
    fn default() -> Self {
        Self { predictor: Predict::<Coordinate>::new() }
    }
}

impl CoordProgram {
    /// The program that sends `template`'s question text and demos (the context has no place in a
    /// DSRs prompt, so a template with a context is refused).
    pub fn from_template(t: &Template) -> Result<Self> {
        anyhow::ensure!(t.context.is_none(), "a DSRs program cannot carry a template context");
        let mut b = Predict::<Coordinate>::builder().instruction(t.instructions.clone());
        for d in &t.demos {
            b = b.demo(Demo::new(
                CoordinateInput { situation: d.situation.clone() },
                CoordinateOutput { action: Letter::from_index(d.answer as usize)? },
            ));
        }
        Ok(Self { predictor: b.build() })
    }
}

impl Module for CoordProgram {
    type Input = CoordinateInput;
    type Output = CoordinateOutput;

    async fn forward(&self, input: CoordinateInput) -> Result<Predicted<CoordinateOutput>, PredictError> {
        self.predictor.call(input).await
    }
}

/// The djev template a saved program state sends: its instruction (or the signature's) and its demos
/// (`situation` + `action` letter -> candidate index).
pub fn template_of_state(state: &ModuleState) -> Result<Template> {
    let p = state.predictors.get("predictor").ok_or_else(|| anyhow!("state has no `predictor` leaf"))?;
    let demos = p
        .demos
        .iter()
        .map(|d| {
            let situation = d.get("situation").and_then(Value::as_str).ok_or_else(|| anyhow!("demo without situation"))?;
            let action = d.get("action").and_then(Value::as_str).ok_or_else(|| anyhow!("demo without action"))?;
            Ok(djev::Demo { situation: situation.to_string(), answer: crate::shim::letter_index(action)? })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Template {
        instructions: p.instruction_override.clone().unwrap_or_else(|| djev::DECISION_INSTRUCTIONS.to_string()),
        context: None,
        demos,
        question_id: "action".into(),
    })
}
