use super::*;
    use std::sync::mpsc;
    #[test]
    fn terminate_wait_must_wait_for_active_callback() {
        struct State {
            entered: mpsc::Sender<()>,
            exit: Mutex<mpsc::Receiver<()>>,
            done: mpsc::Sender<()>,
        }
        extern "system" fn callback(context: *mut c_void, _: bool) {
            let s = unsafe { &*context.cast::<State>() };
            s.entered.send(()).unwrap();
            s.exit.lock().unwrap().recv().unwrap();
            s.done.send(()).unwrap();
        }
        let (entered_tx, entered_rx) = mpsc::channel();
        let (exit_tx, exit_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let state = Box::new(State {
            entered: entered_tx,
            exit: Mutex::new(exit_rx),
            done: done_tx,
        });
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), 0);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(
                q,
                0,
                0,
                (&*state as *const State).cast_mut().cast(),
                Some(callback)
            ),
            0
        );
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let (terminated_tx, terminated_rx) = mpsc::channel();
        let address = q as usize;
        let terminator = std::thread::spawn(move || {
            let hr = XTaskQueueTerminate(address as *const Queue, true, std::ptr::null_mut(), None);
            terminated_tx.send(hr).unwrap();
        });
        let premature = terminated_rx
            .recv_timeout(Duration::from_millis(100))
            .is_ok();
        exit_tx.send(()).unwrap();
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        terminator.join().unwrap();
        XTaskQueueCloseHandle(q);
        assert!(
            !premature,
            "wait=true returned while callback was still blocked"
        );
    }

    #[test]
    fn terminating_composite_must_not_cancel_parent_work() {
        extern "system" fn callback(context: *mut c_void, canceled: bool) {
            unsafe {
                *context.cast::<i32>() = if canceled { 2 } else { 1 };
            }
        }
        let (mut a, mut b) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueCreate(0, 0, &mut a), 0);
        let (mut work, mut completion) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueGetPort(a, 0, &mut work), 0);
        assert_eq!(XTaskQueueGetPort(a, 1, &mut completion), 0);
        assert_eq!(XTaskQueueCreateComposite(work, completion, &mut b), 0);
        let mut ran = 0i32;
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(a, 0, 0, (&mut ran as *mut i32).cast(), Some(callback)),
            0
        );
        assert_eq!(XTaskQueueTerminate(b, true, std::ptr::null_mut(), None), 0);
        let after_terminate = ran;
        let dispatched = XTaskQueueDispatch(a, 0, 0);
        XTaskQueueCloseHandle(a);
        XTaskQueueCloseHandle(b);
        assert_eq!(
            after_terminate, 0,
            "terminating B ran/canceled A's callback"
        );
        assert!(dispatched);
        assert_eq!(ran, 1);
    }
