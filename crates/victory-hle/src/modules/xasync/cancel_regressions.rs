use super::*;
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    #[test]
    fn canceled_pending_worker_must_keep_state_alive() {
        let gate = Arc::new(Barrier::new(2));
        let worker_gate = gate.clone();
        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(
            pending_with(&mut block, std::ptr::null(), move || {
                worker_gate.wait();
                Ok(vec![42])
            }),
            0
        );
        XAsyncCancel(&mut block);
        gate.wait();
        std::thread::sleep(Duration::from_millis(250));
    }

    #[test]
    fn canceled_pending_worker_must_not_complete_reused_block() {
        extern "system" fn stays_pending(_: u32, _: *const ProviderData) -> i32 {
            0
        }
        let gate = Arc::new(Barrier::new(2));
        let worker_gate = gate.clone();
        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(
            pending_with(&mut block, std::ptr::null(), move || {
                worker_gate.wait();
                Err(E_ABORT)
            }),
            0
        );
        XAsyncCancel(&mut block);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(stays_pending)
            ),
            0
        );
        gate.wait();
        for _ in 0..100 {
            if XAsyncGetStatus(&mut block, false) != E_PENDING {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let actual = XAsyncGetStatus(&mut block, false);
        XAsyncCancel(&mut block);
        assert_eq!(actual, E_PENDING, "old worker completed the new operation");
    }
